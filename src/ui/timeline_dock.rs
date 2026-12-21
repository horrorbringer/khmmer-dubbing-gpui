use std::sync::atomic::Ordering;

use gpui_kit::component::{h_resizable, resizable_panel};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::models::*;
use crate::theme::{color_with_alpha, StudioPalette};
use crate::ui::widgets::{
    studio_btn, studio_card, studio_icon_btn, studio_tag, studio_toggle, PillVariant,
};
use crate::ui::{ActiveMenu, StudioApp, TimelineDragKind};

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
                let b = self.timeline_bounds;
                let rel_x = f32::from(ev.position.x - b.origin.x).max(0.0) as f64;
                let t = (rel_x / px_per_sec).clamp(0.0, total_dur);
                self.seek_video((t * 100.0).round() / 100.0, cx);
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
                    studio_btn("dock-expand", "▲ Expand Timeline", PillVariant::Default, false, p)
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
        let active_tools_count = (self.bg_volume > 0.0) as u32
            + (self.bg_volume > 0.0 && self.duck) as u32
            + (self.bg_volume > 0.0 && self.remove_vocals) as u32
            + ((self.dub_volume - 1.0).abs() > 0.01 || self.normalize_dub) as u32
            + (self.diarize) as u32
            + (self.subtitle_format != "none" || self.dual_subtitles || self.burn_subtitles) as u32;
        let has_video = !self.video_path.trim().is_empty();
        let total_cut_sec: f64 = self
            .cut_ranges
            .iter()
            .map(|r| (r.end - r.start).max(0.0))
            .sum();

        div()
            .size_full()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(10.0))
            .overflow_hidden()
            .flex()
            .flex_col()
            // Header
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
                    .gap(px(4.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_dim)
                                    .child("STUDIO MIX & TOOLS"),
                            )
                            .when(active_tools_count > 0, |d| {
                                d.child(studio_tag(
                                    format!("{active_tools_count} on"),
                                    p.info,
                                    p.info_bg,
                                    p.info_border,
                                ))
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .child(
                                studio_icon_btn(
                                    "tools-save-def",
                                    "💾",
                                    PillVariant::Subtle,
                                    self.running,
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.save_studio_defaults(cx);
                                })),
                            )
                            .child(
                                studio_icon_btn(
                                    "tools-reset-def",
                                    "↺",
                                    PillVariant::Subtle,
                                    self.running,
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.reset_studio_defaults(cx);
                                })),
                            )
                            .child(
                                studio_icon_btn(
                                    "tools-presets-menu",
                                    "⋮",
                                    PillVariant::Subtle,
                                    self.running,
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_menu(ActiveMenu::MixPresets, cx);
                                })),
                            ),
                    ),
            )
            // Scrollable tool cards grid
            .child(
                div()
                    .id("tools-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(8.0))
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    // 1. Original Audio & Dub Boost row
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(6.0))
                            .child(
                                studio_card(p)
                                    .when(self.bg_volume > 0.0, |d| d.border_color(p.primary_border))
                                    .flex()
                                    .flex_col()
                                    .gap(px(5.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .child("Original"),
                                            )
                                            .child(studio_tag(
                                                format!("{}%", (self.bg_volume * 100.0).round() as u32),
                                                if self.bg_volume > 0.0 { p.primary } else { p.text_dim },
                                                if self.bg_volume > 0.0 { p.primary_bg } else { p.bg_panel },
                                                p.border,
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(4.0))
                                            .child(
                                                studio_icon_btn("bg-dec", "−", PillVariant::Default, self.running || self.bg_volume <= 0.0, p)
                                                    .h(px(20.0))
                                                    .min_w(px(20.0))
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.bg_volume = ((this.bg_volume - 0.05).max(0.0) * 100.0).round() / 100.0;
                                                        cx.notify();
                                                    })),
                                            )
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .h(px(5.0))
                                                    .rounded(px(999.0))
                                                    .bg(p.border_bright)
                                                    .overflow_hidden()
                                                    .child(
                                                        div()
                                                            .h_full()
                                                            .w(relative((self.bg_volume / 0.5).clamp(0.0, 1.0) as f32))
                                                            .bg(p.primary),
                                                    ),
                                            )
                                            .child(
                                                studio_icon_btn("bg-inc", "+", PillVariant::Default, self.running || self.bg_volume >= 0.5, p)
                                                    .h(px(20.0))
                                                    .min_w(px(20.0))
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.bg_volume = ((this.bg_volume + 0.05).min(0.5) * 100.0).round() / 100.0;
                                                        cx.notify();
                                                    })),
                                            ),
                                    ),
                            )
                            .child(
                                studio_card(p)
                                    .when((self.dub_volume - 1.0).abs() > 0.01 || self.normalize_dub, |d| {
                                        d.border_color(p.primary_border)
                                    })
                                    .flex()
                                    .flex_col()
                                    .gap(px(5.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .child("Dub Boost"),
                                            )
                                            .child(studio_tag(
                                                format!("{:.1}x", self.dub_volume),
                                                if (self.dub_volume - 1.0).abs() > 0.01 {
                                                    p.primary
                                                } else {
                                                    p.text_dim
                                                },
                                                p.bg_panel,
                                                p.border,
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(4.0))
                                            .child(
                                                studio_icon_btn("dub-dec", "−", PillVariant::Default, self.running || self.dub_volume <= 0.5, p)
                                                    .h(px(20.0))
                                                    .min_w(px(20.0))
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.dub_volume = ((this.dub_volume - 0.1).max(0.5) * 10.0).round() / 10.0;
                                                        cx.notify();
                                                    })),
                                            )
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .h(px(5.0))
                                                    .rounded(px(999.0))
                                                    .bg(p.border_bright)
                                                    .overflow_hidden()
                                                    .child(
                                                        div()
                                                            .h_full()
                                                            .w(relative(((self.dub_volume - 0.5) / 1.5).clamp(0.0, 1.0) as f32))
                                                            .bg(p.primary),
                                                    ),
                                            )
                                            .child(
                                                studio_icon_btn("dub-inc", "+", PillVariant::Default, self.running || self.dub_volume >= 2.0, p)
                                                    .h(px(20.0))
                                                    .min_w(px(20.0))
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.dub_volume = ((this.dub_volume + 0.1).min(2.0) * 10.0).round() / 10.0;
                                                        cx.notify();
                                                    })),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(div().text_size(px(10.5)).text_color(p.text_muted).child("Normalize"))
                                            .child(
                                                studio_toggle("tog-norm", self.normalize_dub, self.running, p).on_click(
                                                    cx.listener(|this, _, _, cx| {
                                                        if !this.running {
                                                            this.normalize_dub = !this.normalize_dub;
                                                            cx.notify();
                                                        }
                                                    }),
                                                ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(div().text_size(px(10.5)).text_color(p.text_muted).child("Fit Gaps"))
                                            .child(
                                                studio_toggle("tog-gaps", self.fit_gaps, self.running, p).on_click(
                                                    cx.listener(|this, _, _, cx| {
                                                        if !this.running {
                                                            this.fit_gaps = !this.fit_gaps;
                                                            cx.notify();
                                                        }
                                                    }),
                                                ),
                                            ),
                                    ),
                            ),
                    )
                    // 2. Auto-Duck & Mute Speech toggles
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(6.0))
                            .child(
                                studio_card(p)
                                    .when(self.bg_volume > 0.0 && self.duck, |d| d.border_color(p.cyan))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(11.0)).child("Auto-Duck"))
                                    .child(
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
                                    ),
                            )
                            .child(
                                studio_card(p)
                                    .when(self.bg_volume > 0.0 && self.remove_vocals, |d| d.border_color(p.cyan))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(11.0)).child("Mute Speech"))
                                    .child(
                                        studio_toggle("tog-vocals", self.bg_volume > 0.0 && self.remove_vocals, self.running, p)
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
                                    ),
                            ),
                    )
                    // 3. Diarize card
                    .child(
                        studio_card(p)
                            .when(self.diarize, |d| d.border_color(p.purple))
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(11.0)).font_weight(FontWeight::MEDIUM).child("Speaker Detection (Diarize)"))
                                    .child(
                                        studio_toggle("tog-diarize", self.diarize, self.running, p).on_click(
                                            cx.listener(|this, _, _, cx| {
                                                if !this.running {
                                                    this.diarize = !this.diarize;
                                                    cx.notify();
                                                }
                                            }),
                                        ),
                                    ),
                            )
                            .when(self.diarize, |d| {
                                let mut row = div().flex().items_center().gap(px(4.0));
                                for (val, lbl) in [("", "Auto"), ("2", "2 spk"), ("3", "3 spk"), ("4", "4 spk")] {
                                    let active = self.num_speakers == val;
                                    let v_str = val.to_string();
                                    row = row.child(
                                        studio_btn(
                                            SharedString::from(format!("diar-{lbl}")),
                                            lbl,
                                            if active { PillVariant::PrimaryGhost } else { PillVariant::Default },
                                            self.running,
                                            p,
                                        )
                                        .flex_1()
                                        .h(px(21.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.num_speakers = v_str.clone();
                                            cx.notify();
                                        })),
                                    );
                                }
                                d.child(row)
                            }),
                    )
                    // 4. Cut Parts card
                    .child(
                        studio_card(p)
                            .when(!self.cut_ranges.is_empty() || self.pending_cut_start.is_some(), |d| {
                                d.border_color(p.error_border)
                            })
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(11.0)).font_weight(FontWeight::MEDIUM).child("✂ Cut Parts"))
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
                                    .gap(px(4.0))
                                    .child(
                                        studio_btn(
                                            "cut-in",
                                            match self.pending_cut_start {
                                                Some(s) => format!("In {}", format_timecode(s)),
                                                None => "Cut In".to_string(),
                                            },
                                            if self.pending_cut_start.is_some() {
                                                PillVariant::PrimaryGhost
                                            } else {
                                                PillVariant::Default
                                            },
                                            self.running || self.cutting_video || !has_video,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.mark_cut_start(cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "cut-out",
                                            "Cut Out",
                                            PillVariant::Default,
                                            self.running
                                                || self.cutting_video
                                                || !has_video
                                                || self.pending_cut_start.is_none(),
                                            p,
                                        )
                                        .h(px(22.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.mark_cut_end(cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "cut-intro",
                                            "Cut Intro",
                                            PillVariant::Default,
                                            self.running || self.cutting_video || !has_video || self.current_time < 0.2,
                                            p,
                                        )
                                        .h(px(22.0))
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
                                                || self.video_duration.max(self.waveform_duration) - self.current_time < 0.2,
                                            p,
                                        )
                                        .h(px(22.0))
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
                                            format!("{}–{} ✕", format_timecode(r.start), format_timecode(r.end)),
                                            PillVariant::DangerGhost,
                                            self.running || self.cutting_video,
                                            p,
                                        )
                                        .h(px(20.0))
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
                                        .gap(px(4.0))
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
                                            .h(px(23.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.apply_cuts(cx);
                                            })),
                                        )
                                        .child(
                                            studio_btn(
                                                "clear-cuts",
                                                "Clear",
                                                PillVariant::Default,
                                                self.running || self.cutting_video,
                                                p,
                                            )
                                            .h(px(23.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.cut_ranges.clear();
                                                this.pending_cut_start = None;
                                                cx.notify();
                                            })),
                                        ),
                                )
                            }),
                    )
                    // 5. Subtitles card
                    .child(
                        studio_card(p)
                            .when(self.subtitle_format != "none" || self.burn_subtitles, |d| {
                                d.border_color(p.primary_border)
                            })
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(11.0)).font_weight(FontWeight::MEDIUM).child("Subtitles & Burn-in"))
                                    .child(
                                        studio_toggle("tog-burn", self.burn_subtitles, self.running, p).on_click(
                                            cx.listener(|this, _, _, cx| {
                                                if !this.running {
                                                    this.burn_subtitles = !this.burn_subtitles;
                                                    cx.notify();
                                                }
                                            }),
                                        ),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.0))
                                    .child(
                                        studio_btn(
                                            "sub-fmt-btn",
                                            format!(
                                                "Export: {} ▾",
                                                match self.subtitle_format.as_str() {
                                                    "srt" => ".SRT",
                                                    "vtt" => ".VTT",
                                                    _ => "None",
                                                }
                                            ),
                                            PillVariant::Default,
                                            self.running,
                                            p,
                                        )
                                        .flex_1()
                                        .h(px(22.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_menu(ActiveMenu::SubFormat, cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "sub-dual-btn",
                                            if self.dual_subtitles { "Dual ✓" } else { "Dual" },
                                            if self.dual_subtitles {
                                                PillVariant::PrimaryGhost
                                            } else {
                                                PillVariant::Default
                                            },
                                            self.running,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.dual_subtitles = !this.dual_subtitles;
                                            cx.notify();
                                        })),
                                    ),
                            )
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
                                            if active { PillVariant::PrimaryGhost } else { PillVariant::Default },
                                            self.running,
                                            p,
                                        )
                                        .h(px(21.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.subtitle_font_size = sz;
                                            this.subtitle_margin_v = mg;
                                            this.subtitle_position = pos;
                                            this.subtitle_box = bx;
                                            this.subtitle_style = st;
                                            cx.notify();
                                        })),
                                    );
                                }
                                d.child(prow).child(
                                    div()
                                        .grid()
                                        .grid_cols(2)
                                        .gap(px(4.0))
                                        .child(
                                            studio_btn(
                                                "sub-sz-btn",
                                                format!("{}px ▾", self.subtitle_font_size),
                                                PillVariant::Default,
                                                self.running,
                                                p,
                                            )
                                            .h(px(21.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.toggle_menu(ActiveMenu::SubFontSize, cx);
                                            })),
                                        )
                                        .child(
                                            studio_btn(
                                                "sub-mg-btn",
                                                format!("Margin {} ▾", self.subtitle_margin_v),
                                                PillVariant::Default,
                                                self.running,
                                                p,
                                            )
                                            .h(px(21.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.toggle_menu(ActiveMenu::SubMargin, cx);
                                            })),
                                        )
                                        .child(
                                            studio_btn(
                                                "sub-pos-btn",
                                                if self.subtitle_position == SubtitlePosition::Top {
                                                    "Pos: Top"
                                                } else {
                                                    "Pos: Bottom"
                                                },
                                                PillVariant::Default,
                                                self.running,
                                                p,
                                            )
                                            .h(px(21.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.subtitle_position = match this.subtitle_position {
                                                    SubtitlePosition::Bottom => SubtitlePosition::Top,
                                                    SubtitlePosition::Top => SubtitlePosition::Bottom,
                                                };
                                                cx.notify();
                                            })),
                                        )
                                        .child(
                                            studio_btn(
                                                "sub-box-btn",
                                                if self.subtitle_box { "Box ✓" } else { "Mask Box" },
                                                if self.subtitle_box {
                                                    PillVariant::PrimaryGhost
                                                } else {
                                                    PillVariant::Default
                                                },
                                                self.running,
                                                p,
                                            )
                                            .h(px(21.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.subtitle_box = !this.subtitle_box;
                                                cx.notify();
                                            })),
                                        ),
                                )
                            }),
                    )
                    // 6. Cover Sub / Logo Blur Mask card
                    .child(
                        studio_card(p)
                            .when(self.blur_region.enabled, |d| d.border_color(p.primary_border))
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(11.0)).font_weight(FontWeight::MEDIUM).child("Cover Sub / Logo"))
                                    .child(
                                        studio_toggle("tog-blur", self.blur_region.enabled, self.running, p).on_click(
                                            cx.listener(|this, _, _, cx| {
                                                if !this.running {
                                                    this.blur_region.enabled = !this.blur_region.enabled;
                                                    cx.notify();
                                                }
                                            }),
                                        ),
                                    ),
                            )
                            .when(self.blur_region.enabled, |d| {
                                let mut presets_row = div().flex().gap(px(4.0));
                                for pre in BLUR_REGION_PRESETS {
                                    let (x, y, w, h) = (pre.x, pre.y, pre.w, pre.h);
                                    presets_row = presets_row.child(
                                        studio_btn(
                                            SharedString::from(format!("blur-pre-{}", pre.key)),
                                            pre.label,
                                            PillVariant::Default,
                                            self.running,
                                            p,
                                        )
                                        .flex_1()
                                        .h(px(20.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.blur_region.x = x;
                                            this.blur_region.y = y;
                                            this.blur_region.w = w;
                                            this.blur_region.h = h;
                                            cx.notify();
                                        })),
                                    );
                                }
                                d.child(presets_row).child(
                                    div()
                                        .flex()
                                        .gap(px(4.0))
                                        .child(
                                            studio_btn(
                                                "blur-mode-blur",
                                                "Blur",
                                                if self.blur_region.mode == BlurMode::Blur {
                                                    PillVariant::PrimaryGhost
                                                } else {
                                                    PillVariant::Default
                                                },
                                                self.running,
                                                p,
                                            )
                                            .flex_1()
                                            .h(px(20.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.blur_region.mode = BlurMode::Blur;
                                                cx.notify();
                                            })),
                                        )
                                        .child(
                                            studio_btn(
                                                "blur-mode-solid",
                                                "Solid Bar",
                                                if self.blur_region.mode == BlurMode::Solid {
                                                    PillVariant::PrimaryGhost
                                                } else {
                                                    PillVariant::Default
                                                },
                                                self.running,
                                                p,
                                            )
                                            .flex_1()
                                            .h(px(20.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.blur_region.mode = BlurMode::Solid;
                                                cx.notify();
                                            })),
                                        ),
                                )
                            }),
                    ),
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
        let speakers = self.speakers();
        let has_segments = !self.segments.is_empty();
        let has_video = !self.video_path.trim().is_empty();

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
                let pal = get_speaker_palette(&seg.speaker, &speakers);
                let preview = self.preview_meta.get(&idx);
                let warn = get_segment_warning(seg, preview, self.segments.get(idx + 1));
                let is_active = self.active_index == Some(idx);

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
                                            .text_size(px(10.0))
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

        // Ruler ticks row
        let mut ruler = div()
            .relative()
            .w(px(track_width))
            .h(px(22.0))
            .border_b_1()
            .border_color(p.border)
            .bg(p.bg_elevated);
        let mut t = 0usize;
        while (t as f64) <= total_dur {
            let x = (t as f32) * px_per_sec;
            ruler = ruler.child(
                div()
                    .absolute()
                    .left(px(x + 3.0))
                    .top(px(4.0))
                    .text_size(px(10.0))
                    .text_color(ruler_text)
                    .child(format_ruler_time(t as f64)),
            );
            t += tick_step;
        }

        // GPU-painted Waveform canvas
        let wf_canvas = canvas(
            |_bounds, _window, _cx| {},
            move |bounds, _, window, _cx| {
                let w = f32::from(bounds.size.width).max(1.0);
                let h = f32::from(bounds.size.height).max(1.0);
                // Grid lines
                let mut gt = 0usize;
                while (gt as f64) <= total_dur {
                    let gx = bounds.origin.x + px((gt as f32) * px_per_sec);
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
                let mid_y = f32::from(bounds.origin.y) + h / 2.0;
                let max_h = (h * 0.84).max(4.0);
                for i in 0..bar_count {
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
                    .bg(color_with_alpha(0xef4444, 0.24))
                    .border_x_1()
                    .border_color(rgb(0xef4444)),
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
                    .bg(rgb(0xf87171)),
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
                .bg(rgb(0xef4444))
                .child(
                    div()
                        .absolute()
                        .top_0()
                        .left(px(-4.0))
                        .size(px(10.0))
                        .rounded_b(px(3.0))
                        .bg(rgb(0xef4444)),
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
                            .gap(px(5.0))
                            .child(
                                studio_icon_btn("tl-collapse", "▼", PillVariant::Subtle, false, p)
                                    .h(px(22.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.dock_collapsed = true;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_muted)
                                    .child(format_timecode(self.current_time)),
                            )
                            .child(
                                studio_icon_btn("tl-zoom-out", "−", PillVariant::Default, false, p)
                                    .h(px(22.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.px_per_sec = (this.px_per_sec * 0.8).clamp(20.0, 160.0);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                studio_icon_btn("tl-zoom-in", "+", PillVariant::Default, false, p)
                                    .h(px(22.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.px_per_sec = (this.px_per_sec * 1.25).clamp(20.0, 160.0);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                studio_btn("tl-zoom-fit", "Fit", PillVariant::Default, false, p)
                                    .h(px(22.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        let dur = this.total_timeline_duration().max(1.0) as f32;
                                        this.px_per_sec = (720.0 / dur).clamp(20.0, 160.0);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                studio_btn(
                                    "tl-nudge-l",
                                    "-0.1s",
                                    PillVariant::Default,
                                    self.running || self.active_index.is_none(),
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.nudge_active_segment(-0.1, cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "tl-nudge-r",
                                    "+0.1s",
                                    PillVariant::Default,
                                    self.running || self.active_index.is_none(),
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.nudge_active_segment(0.1, cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "tl-split",
                                    "✂ Split",
                                    PillVariant::Default,
                                    self.running || self.active_index.is_none(),
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, window, cx| {
                                    if let Some(idx) = this.active_index {
                                        this.split_segment(idx, window, cx);
                                    }
                                })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(if self.preview_all_running {
                                studio_btn("tl-stop-prev-all", "■ Stop Check", PillVariant::DangerGhost, false, p)
                                    .h(px(22.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.preview_all_stop.store(true, Ordering::Release);
                                        cx.notify();
                                    }))
                            } else {
                                studio_btn(
                                    "tl-prev-all",
                                    format!("Check All ({}/{})", self.preview_meta.len(), self.segments.len()),
                                    PillVariant::Default,
                                    self.running || !has_segments,
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.preview_all_segments(cx);
                                }))
                            })
                            .child(
                                studio_btn(
                                    "tl-prev-mix",
                                    if self.mix_preview_loading {
                                        "Mixing…"
                                    } else if self.mix_preview_playing {
                                        "■ Stop Mix"
                                    } else {
                                        "♫ Mix Preview"
                                    },
                                    if self.mix_preview_playing {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    self.running || !has_video || !has_segments || self.translated_json_path.is_empty(),
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.preview_dub_mix(cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "tl-render-dub",
                                    "Render Dub",
                                    PillVariant::Primary,
                                    self.running || !has_video || !has_segments,
                                    p,
                                )
                                .h(px(22.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.run_pipeline("render", cx);
                                })),
                            ),
                    ),
            )
            // Horizontally scrollable track container
            .child(
                div()
                    .id("timeline-track-scroller")
                    .flex_1()
                    .min_h_0()
                    .overflow_x_scroll()
                    .child(track_stack),
            )
    }
}
