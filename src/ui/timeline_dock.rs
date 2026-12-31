use std::sync::atomic::Ordering;

use gpui_kit::assets::IconName;
use gpui_kit::component::{h_resizable, resizable_panel};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::models::*;
use crate::theme::{color_with_alpha, StudioPalette, StudioTokens, MONO_FONT_FAMILY};
use crate::ui::widgets::{
    panel_tab_btn, studio_btn, studio_btn_icon, studio_icon_btn_svg, studio_segment_item,
    studio_select, studio_tag, studio_toggle, toolbar_sep, with_tooltip, PillVariant,
};
use crate::ui::{ActiveMenu, StudioApp, TimelineDragKind, ToolsTab};

const TL_MIN_ZOOM: f32 = 12.0;
const TL_MAX_ZOOM: f32 = 240.0;
const TL_HEADER_W: f32 = 88.0;
const TL_RULER_H: f32 = 24.0;
const TL_CLIPS_H: f32 = 48.0;
const TL_WAVEFORM_H: f32 = 44.0;
const TL_MINIMAP_H: f32 = 20.0;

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

    pub fn follow_playhead_in_timeline(&mut self, time_sec: f64) {
        let vp_w = f32::from(self.timeline_viewport_bounds.size.width);
        if vp_w < 60.0 {
            return;
        }
        let zoom = self.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
        let playhead_x = (time_sec.max(0.0) as f32) * zoom;
        let scroll_x = (-f32::from(self.timeline_scroll_handle.offset().x)).max(0.0);
        let left_margin = 24.0_f32;
        let right_margin = (vp_w * 0.14).clamp(36.0, 96.0);
        if playhead_x < scroll_x + left_margin || playhead_x > scroll_x + vp_w - right_margin {
            let max_scroll = ((self.total_timeline_duration() as f32) * zoom - vp_w).max(0.0);
            let target = (playhead_x - vp_w * 0.22).clamp(0.0, max_scroll);
            self.timeline_scroll_handle
                .set_offset(point(px(-target), px(0.0)));
        }
    }

    pub fn center_timeline_on_time(&mut self, time_sec: f64) {
        let vp_w = f32::from(self.timeline_viewport_bounds.size.width);
        if vp_w < 60.0 {
            return;
        }
        let zoom = self.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
        let target_x = (time_sec.max(0.0) as f32) * zoom;
        let max_scroll = ((self.total_timeline_duration() as f32) * zoom - vp_w).max(0.0);
        let next_scroll = (target_x - vp_w * 0.5).clamp(0.0, max_scroll);
        self.timeline_scroll_handle
            .set_offset(point(px(-next_scroll), px(0.0)));
    }

    pub fn zoom_timeline(
        &mut self,
        next_px_per_sec: f32,
        anchor_screen_x: Option<f32>,
        cx: &mut Context<Self>,
    ) {
        let old_zoom = self.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
        let new_zoom = next_px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
        if (new_zoom - old_zoom).abs() < 0.05 {
            return;
        }
        let vp_origin_x = f32::from(self.timeline_viewport_bounds.origin.x);
        let vp_w = f32::from(self.timeline_viewport_bounds.size.width).max(200.0);
        let old_scroll_x = (-f32::from(self.timeline_scroll_handle.offset().x)).max(0.0);

        let anchor_vp_x = if let Some(sx) = anchor_screen_x {
            (sx - vp_origin_x).clamp(0.0, vp_w)
        } else {
            let playhead_vp = (self.current_time as f32) * old_zoom - old_scroll_x;
            if playhead_vp >= 0.0 && playhead_vp <= vp_w {
                playhead_vp
            } else {
                vp_w * 0.5
            }
        };

        let anchor_time = ((old_scroll_x + anchor_vp_x) / old_zoom).max(0.0);
        let max_scroll = ((self.total_timeline_duration() as f32) * new_zoom - vp_w).max(0.0);
        let next_scroll = (anchor_time * new_zoom - anchor_vp_x).clamp(0.0, max_scroll);
        self.px_per_sec = new_zoom;
        self.timeline_scroll_handle
            .set_offset(point(px(-next_scroll), px(0.0)));
        cx.notify();
    }

    pub fn handle_global_mouse_move(&mut self, ev: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(drag) = self.timeline_drag.clone() else {
            return;
        };
        let total_dur = self.total_timeline_duration();
        let px_per_sec = self.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM) as f64;
        let alt_bypass = ev.modifiers.alt;

        match drag {
            TimelineDragKind::Scrub => {
                let b = this_bounds_or_zero(self.timeline_bounds);
                let rel_x = f32::from(ev.position.x - b.origin.x).max(0.0) as f64;
                let t = (rel_x / px_per_sec).clamp(0.0, total_dur);
                self.seek_video((t * 100.0).round() / 100.0, cx);
            }
            TimelineDragKind::MinimapScrub => {
                let b = self.timeline_minimap_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let t = ((rel * total_dur) * 100.0).round() / 100.0;
                self.seek_video(t, cx);
                self.center_timeline_on_time(t);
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
            TimelineDragKind::BlurMove {
                idx,
                origin_x,
                origin_y,
                initial_x,
                initial_y,
            } => {
                let (_vx, _vy, vw, vh) = self.video_content_rect();
                if vw <= 1.0 || vh <= 1.0 {
                    return;
                }
                let Some(region) = self.blur_regions.get_mut(idx) else {
                    return;
                };
                let dx_n = ((f32::from(ev.position.x) - origin_x) / vw) as f64;
                let dy_n = ((f32::from(ev.position.y) - origin_y) / vh) as f64;
                let mut cx_n = initial_x + dx_n + region.w * 0.5;
                let mut cy_n = initial_y + dy_n + region.h * 0.5;
                let mut snap_x = false;
                let mut snap_y = false;

                if !alt_bypass {
                    if (cx_n - 0.5).abs() <= 0.015 {
                        cx_n = 0.5;
                        snap_x = true;
                    }
                    if (cy_n - 0.5).abs() <= 0.015 {
                        cy_n = 0.5;
                        snap_y = true;
                    }
                    if region.angle.abs() < 0.05 {
                        let left = cx_n - region.w * 0.5;
                        let right = cx_n + region.w * 0.5;
                        let top = cy_n - region.h * 0.5;
                        let bottom = cy_n + region.h * 0.5;
                        if left.abs() <= 0.012 {
                            cx_n = region.w * 0.5;
                        } else if (1.0 - right).abs() <= 0.012 {
                            cx_n = 1.0 - region.w * 0.5;
                        }
                        if top.abs() <= 0.012 {
                            cy_n = region.h * 0.5;
                        } else if (1.0 - bottom).abs() <= 0.012 {
                            cy_n = 1.0 - region.h * 0.5;
                        }
                    }
                }

                if region.angle.abs() < 0.05 {
                    let x = (cx_n - region.w * 0.5).clamp(0.0, (1.0 - region.w).max(0.0));
                    let y = (cy_n - region.h * 0.5).clamp(0.0, (1.0 - region.h).max(0.0));
                    region.x = (x * 10000.0).round() / 10000.0;
                    region.y = (y * 10000.0).round() / 10000.0;
                } else {
                    cx_n = cx_n.clamp(0.02, 0.98);
                    cy_n = cy_n.clamp(0.02, 0.98);
                    region.x = ((cx_n - region.w * 0.5) * 10000.0).round() / 10000.0;
                    region.y = ((cy_n - region.h * 0.5) * 10000.0).round() / 10000.0;
                }
                self.blur_center_snap = (snap_x, snap_y);
                cx.notify();
            }
            TimelineDragKind::BlurResize {
                idx,
                handle,
                anchor_px,
                initial,
            } => {
                let (vx, vy, vw, vh) = self.video_content_rect();
                if vw <= 1.0 || vh <= 1.0 {
                    return;
                }
                let next = resize_blur_region_rotated(
                    initial,
                    handle,
                    anchor_px,
                    (f32::from(ev.position.x), f32::from(ev.position.y)),
                    vx,
                    vy,
                    vw,
                    vh,
                    ev.modifiers.shift,
                );
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    *region = next;
                    cx.notify();
                }
            }
            TimelineDragKind::BlurRotate {
                idx,
                center_px,
                start_mouse_rad,
                initial_angle,
            } => {
                let dy = (f32::from(ev.position.y) - center_px.1) as f64;
                let dx = (f32::from(ev.position.x) - center_px.0) as f64;
                if dx.hypot(dy) < 4.0 {
                    return;
                }
                let cur_rad = dy.atan2(dx);
                let delta_deg = (cur_rad - start_mouse_rad).to_degrees();
                let next_angle = snap_blur_angle(initial_angle + delta_deg, ev.modifiers.shift, alt_bypass);
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    if (region.angle - next_angle).abs() > 0.01 {
                        region.angle = next_angle;
                        cx.notify();
                    }
                }
            }
            TimelineDragKind::BlurDraw { idx, origin_norm } => {
                let (vx, vy, vw, vh) = self.video_content_rect();
                if vw <= 1.0 || vh <= 1.0 {
                    return;
                }
                let cur_x = (((f32::from(ev.position.x) - vx) / vw).clamp(0.0, 1.0)) as f64;
                let cur_y = (((f32::from(ev.position.y) - vy) / vh).clamp(0.0, 1.0)) as f64;
                let mut dx = cur_x - origin_norm.0;
                let mut dy = cur_y - origin_norm.1;
                if ev.modifiers.shift {
                    // Square in pixel space
                    let side_px = (dx.abs() * vw as f64).max(dy.abs() * vh as f64);
                    let sx = if dx >= 0.0 { 1.0 } else { -1.0 };
                    let sy = if dy >= 0.0 { 1.0 } else { -1.0 };
                    dx = sx * (side_px / vw as f64).min(if sx > 0.0 { 1.0 - origin_norm.0 } else { origin_norm.0 });
                    dy = sy * (side_px / vh as f64).min(if sy > 0.0 { 1.0 - origin_norm.1 } else { origin_norm.1 });
                }
                let end_x = (origin_norm.0 + dx).clamp(0.0, 1.0);
                let end_y = (origin_norm.1 + dy).clamp(0.0, 1.0);
                let x = origin_norm.0.min(end_x);
                let y = origin_norm.1.min(end_y);
                let w = (end_x - origin_norm.0).abs().max(0.005);
                let h = (end_y - origin_norm.1).abs().max(0.005);
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    region.x = (x * 10000.0).round() / 10000.0;
                    region.y = (y * 10000.0).round() / 10000.0;
                    region.w = (w * 10000.0).round() / 10000.0;
                    region.h = (h * 10000.0).round() / 10000.0;
                    cx.notify();
                }
            }
            TimelineDragKind::BlurStrengthSlider { idx } => {
                let b = self.blur_strength_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (4.0 + rel * 32.0).round().clamp(4.0, 36.0) as u32;
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    if region.strength != next {
                        region.strength = next;
                        cx.notify();
                    }
                }
            }
            TimelineDragKind::BlurOpacitySlider { idx } => {
                let b = self.blur_opacity_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = ((0.05 + rel * 0.95) * 100.0).round().clamp(5.0, 100.0) / 100.0;
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    if (region.opacity - next).abs() > 0.001 {
                        region.opacity = next;
                        cx.notify();
                    }
                }
            }
            TimelineDragKind::BlurFeatherSlider { idx } => {
                let b = self.blur_feather_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (rel * 40.0).round().clamp(0.0, 40.0) as u32;
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    if region.feather != next {
                        region.feather = next;
                        cx.notify();
                    }
                }
            }
            TimelineDragKind::BlurAngleSlider { idx } => {
                let b = self.blur_angle_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let raw = -180.0 + rel * 360.0;
                let next = snap_blur_angle(raw, ev.modifiers.shift, alt_bypass);
                if let Some(region) = self.blur_regions.get_mut(idx) {
                    if (region.angle - next).abs() > 0.01 {
                        region.angle = next;
                        cx.notify();
                    }
                }
            }
            TimelineDragKind::SubtitleMove {
                origin_x,
                origin_y,
                initial_x,
                initial_y,
            } => {
                let (_vx, _vy, vw, vh) = self.video_content_rect();
                if vw <= 1.0 || vh <= 1.0 {
                    return;
                }
                let dx_n = ((f32::from(ev.position.x) - origin_x) / vw) as f64;
                let dy_n = ((f32::from(ev.position.y) - origin_y) / vh) as f64;
                let mut nx = (initial_x + dx_n).clamp(0.05, 0.95);
                let ny = (initial_y + dy_n).clamp(0.06, 0.96);
                let mut snapped = false;
                if !alt_bypass && (nx - 0.5).abs() <= 0.018 {
                    nx = 0.5;
                    snapped = true;
                }
                self.subtitle_position = SubtitlePosition::Custom;
                self.subtitle_config.custom_x = (nx * 1000.0).round() / 1000.0;
                self.subtitle_config.custom_y = (ny * 1000.0).round() / 1000.0;
                self.subtitle_center_snap = snapped;
                cx.notify();
            }
            TimelineDragKind::SubtitleSizeSlider => {
                let b = self.sub_size_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (12.0 + rel * 52.0).round().clamp(12.0, 64.0) as u32;
                if self.subtitle_font_size != next {
                    self.subtitle_font_size = next;
                    cx.notify();
                }
            }
            TimelineDragKind::SubtitleOutlineSlider => {
                let b = self.sub_outline_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (rel * 8.0).round().clamp(0.0, 8.0) as u32;
                if self.subtitle_config.outline_width != next {
                    self.subtitle_config.outline_width = next;
                    cx.notify();
                }
            }
            TimelineDragKind::SubtitleShadowSlider => {
                let b = self.sub_shadow_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (rel * 6.0).round().clamp(0.0, 6.0) as u32;
                if self.subtitle_config.shadow_depth != next {
                    self.subtitle_config.shadow_depth = next;
                    cx.notify();
                }
            }
            TimelineDragKind::SubtitleBoxOpacitySlider => {
                let b = self.sub_box_opacity_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (rel * 100.0).round().clamp(0.0, 100.0) / 100.0;
                if (self.subtitle_config.box_opacity - next).abs() > 0.001 {
                    self.subtitle_config.box_opacity = next;
                    self.subtitle_box = next >= 0.04;
                    cx.notify();
                }
            }
            TimelineDragKind::SubtitleMarginSlider => {
                let b = self.sub_margin_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let next = (4.0 + rel * 156.0).round().clamp(4.0, 160.0) as u32;
                if self.subtitle_margin_v != next {
                    self.subtitle_margin_v = next;
                    cx.notify();
                }
            }
            TimelineDragKind::SubtitleMaxCharsSlider => {
                let b = self.sub_max_chars_slider_bounds;
                let w = f32::from(b.size.width).max(1.0);
                let rel = ((f32::from(ev.position.x - b.origin.x)) / w).clamp(0.0, 1.0) as f64;
                let raw = (rel * 60.0).round() as u32;
                let next = if raw < 16 { 0 } else { raw.min(60) };
                if self.subtitle_config.max_chars_per_line != next {
                    self.subtitle_config.max_chars_per_line = next;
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
        let fine = (raw_time * 20.0).round() / 20.0; // 50ms precision
        if !self.timeline_snap || alt_bypass {
            return (fine, None);
        }
        let threshold = (10.0 / self.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM) as f64).min(0.22);
        let mut targets = vec![0.0, self.current_time];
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
        for r in &self.cut_ranges {
            targets.push(r.start);
            targets.push(r.end);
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
            None => (fine, None),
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
                .bg(p.bg_elevated)
                .border_1()
                .border_color(p.border)
                .rounded(px(StudioTokens::RADIUS_LG))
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
        let subs_active = self.subtitle_format != "none"
            || self.dual_subtitles
            || self.burn_subtitles
            || self.soft_subtitles;
        let video_active =
            !self.cut_ranges.is_empty() || self.blur_regions.iter().any(|r| r.enabled);

        div()
            .size_full()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(StudioTokens::RADIUS_LG))
            .overflow_hidden()
            .flex()
            .flex_col()
            // Adobe-style Panel Header (Tabs right in the 34px titlebar + Save/Reset!)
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
                    .gap(px(4.0))
                    .child(
                        div()
                            .h_full()
                            .flex()
                            .items_center()
                            .gap(px(1.0))
                            .child(
                                panel_tab_btn(
                                    "tab-tools-audio",
                                    "Audio",
                                    self.tools_tab == ToolsTab::Audio,
                                    false,
                                    false,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.tools_tab = ToolsTab::Audio;
                                    cx.notify();
                                })),
                            )
                            .child(
                                panel_tab_btn(
                                    "tab-tools-subs",
                                    "Subtitles",
                                    self.tools_tab == ToolsTab::Subtitles,
                                    false,
                                    subs_active,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.tools_tab = ToolsTab::Subtitles;
                                    cx.notify();
                                })),
                            )
                            .child(
                                panel_tab_btn(
                                    "tab-tools-video",
                                    "Video",
                                    self.tools_tab == ToolsTab::Video,
                                    false,
                                    video_active,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.tools_tab = ToolsTab::Video;
                                    cx.notify();
                                })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .child(with_tooltip(
                                studio_icon_btn_svg(
                                    "tools-save-def",
                                    IconName::SaveCheck,
                                    PillVariant::Subtle,
                                    self.running,
                                    p,
                                )
                                .h(px(22.0))
                                .min_w(px(22.0))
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
                                studio_icon_btn_svg(
                                    "tools-reset-def",
                                    IconName::RotateCcw,
                                    PillVariant::Subtle,
                                    self.running,
                                    p,
                                )
                                .h(px(22.0))
                                .min_w(px(22.0))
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
                                    .px(px(6.0))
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
                                    .px(px(6.0))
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
                    ))
                    .child(inspector_toggle_row(
                        "Match Actor Delivery",
                        if self.tts_backend == "gemini" {
                            "Follow original gender, acting emotion & energy per line"
                        } else {
                            "Follow original gender, speaking pace & energy per line"
                        },
                        studio_toggle("tog-delivery", self.match_delivery, self.running, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.match_delivery = !this.match_delivery;
                                    cx.notify();
                                }
                            })),
                        p,
                    )),
            )
            // 4. Speakers & Voice Management (always manageable, even with Detect Speakers off)
            .child({
                let speakers = self.speakers();
                let primary_spk = speakers
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "SPEAKER_00".to_string());
                let primary_voice = self
                    .speaker_voices
                    .get(&primary_spk)
                    .map(|s| s.as_str())
                    .unwrap_or(&self.tts_voice);
                let primary_voice_label = voice_label(primary_voice);
                let is_previewing_primary =
                    self.previewing_speaker.as_deref() == Some(primary_spk.as_str());
                let spk_for_menu = primary_spk.clone();
                let spk_for_prev = primary_spk.clone();
                let spk_count = speakers.len();

                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("SPEAKERS & VOICES", p))
                    .child(inspector_toggle_row(
                        "Detect Speakers",
                        "Auto-separate voices during transcription",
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
                    })
                    .when(supports_voice_picker(&self.tts_backend), |d| {
                        d.child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_muted)
                                        .child(if spk_count > 1 {
                                            format!("{primary_spk} Voice")
                                        } else {
                                            "Khmer Voice".to_string()
                                        }),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.0))
                                        .child(
                                            studio_select(
                                                "aud-default-voice",
                                                primary_voice_label,
                                                self.active_menu
                                                    == Some(ActiveMenu::SpeakerVoice(
                                                        spk_for_menu.clone(),
                                                    )),
                                                self.running,
                                                p,
                                            )
                                            .h(px(24.0))
                                            .on_click(cx.listener(
                                                move |this, ev: &ClickEvent, _, cx| {
                                                    if !this.running {
                                                        this.toggle_menu_at(
                                                            ActiveMenu::SpeakerVoice(
                                                                spk_for_menu.clone(),
                                                            ),
                                                            ev.position(),
                                                            cx,
                                                        );
                                                    }
                                                },
                                            )),
                                        )
                                        .child(with_tooltip(
                                            studio_icon_btn_svg(
                                                "aud-prev-voice",
                                                if is_previewing_primary {
                                                    IconName::LoaderCircle
                                                } else {
                                                    IconName::Play
                                                },
                                                PillVariant::PrimaryGhost,
                                                self.running || is_previewing_primary,
                                                p,
                                            )
                                            .h(px(24.0))
                                            .min_w(px(24.0))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.preview_speaker_voice(
                                                    spk_for_prev.clone(),
                                                    cx,
                                                );
                                            })),
                                            "Preview Khmer voice sample",
                                        )),
                                ),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                studio_btn(
                                    "aud-manage-voices",
                                    format!("Manage Voices ({spk_count})"),
                                    if self.show_speaker_bar {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    false,
                                    p,
                                )
                                .flex_1()
                                .justify_center()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_speaker_bar = !this.show_speaker_bar;
                                    cx.notify();
                                })),
                            )
                            .child(
                                studio_btn_icon(
                                    "aud-add-speaker",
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
                    .when(!self.diarize, |d| {
                        d.child(
                            div()
                                .text_size(px(10.0))
                                .text_color(p.text_dim)
                                .child("Manual speaker & voice assignment stays active even with Detect Speakers off."),
                        )
                    })
            })
    }

    fn render_subtitles_tools_tab(
        &self,
        p: &StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let cfg = &self.subtitle_config;
        let has_segs = !self.segments.is_empty();
        let has_video = !self.video_path.trim().is_empty() || !self.finished_video.trim().is_empty();

        let sz_pct = ((self.subtitle_font_size.clamp(12, 64) - 12) as f32 / 52.0).clamp(0.0, 1.0);
        let out_pct = (cfg.outline_width.min(8) as f32 / 8.0).clamp(0.0, 1.0);
        let shd_pct = (cfg.shadow_depth.min(6) as f32 / 6.0).clamp(0.0, 1.0);
        let effective_box_op = if self.subtitle_box && cfg.box_opacity < 0.04 {
            0.72_f32
        } else {
            (cfg.box_opacity as f32).clamp(0.0, 1.0)
        };
        let mg_pct = ((self.subtitle_margin_v.clamp(4, 160) - 4) as f32 / 156.0).clamp(0.0, 1.0);
        let wrap_pct = (cfg.max_chars_per_line.min(60) as f32 / 60.0).clamp(0.0, 1.0);

        // 8 Style templates (4x2 grid)
        let mut templates_grid = div().grid().grid_cols(4).gap(px(4.0));
        for st in SubtitleStyle::ALL {
            let active = self.subtitle_style == st;
            templates_grid = templates_grid.child(
                studio_btn(
                    SharedString::from(format!("sub-pre-{}", st.as_str())),
                    st.label(),
                    if active {
                        PillVariant::PrimaryGhost
                    } else {
                        PillVariant::Default
                    },
                    self.running,
                    p,
                )
                .h(px(23.0))
                .px(px(4.0))
                .justify_center()
                .text_size(px(10.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if !this.running {
                        this.apply_subtitle_style_preset(st, cx);
                    }
                })),
            );
        }

        // Saved custom style presets
        let mut saved_presets_row = div().flex().flex_wrap().items_center().gap(px(4.0));
        saved_presets_row = saved_presets_row.child(
            studio_btn_icon(
                "sub-save-preset",
                IconName::Plus,
                "Save Style",
                PillVariant::PrimaryGhost,
                self.running,
                p,
            )
            .h(px(21.0))
            .px(px(6.0))
            .text_size(px(10.0))
            .on_click(cx.listener(|this, _, _, cx| {
                if !this.running {
                    this.save_current_subtitle_preset(cx);
                }
            })),
        );
        for pre in &self.subtitle_presets {
            let pre_clone = pre.clone();
            let pre_id_del = pre.id.clone();
            saved_presets_row = saved_presets_row.child(
                div()
                    .id(SharedString::from(format!("sub-usr-{}", pre.id)))
                    .h(px(21.0))
                    .pl(px(7.0))
                    .pr(px(3.0))
                    .rounded(px(5.0))
                    .bg(p.bg_elevated)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .cursor_pointer()
                    .hover(|s| s.border_color(p.primary))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !this.running {
                            this.apply_saved_subtitle_preset(&pre_clone, cx);
                        }
                    }))
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(p.text_main)
                            .child(pre.name.clone()),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("sub-usr-del-{}", pre.id)))
                            .size(px(14.0))
                            .rounded(px(3.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.0))
                            .text_color(p.text_dim)
                            .hover(|s| s.bg(p.error_bg).text_color(p.error))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.delete_subtitle_preset(&pre_id_del, cx);
                            }))
                            .child("×"),
                    ),
            );
        }

        // Color swatch row builder helper
        let render_color_row = |id_prefix: &'static str,
                                label: &'static str,
                                swatches: &[(&'static str, u32)],
                                cur_hex: u32,
                                on_pick: fn(&mut StudioApp, u32),
                                cx: &mut Context<Self>| {
            let mut row = div().flex().items_center().justify_between().gap(px(6.0)).child(
                div()
                    .text_size(px(10.5))
                    .text_color(p.text_muted)
                    .child(label),
            );
            let mut dots = div().flex().items_center().gap(px(4.0));
            for &(cname, chex) in swatches {
                let active = cur_hex == chex;
                dots = dots.child(with_tooltip(
                    div()
                        .id(SharedString::from(format!("{id_prefix}-{chex:06x}")))
                        .size(px(16.0))
                        .rounded(px(999.0))
                        .bg(rgb(chex))
                        .border_2()
                        .border_color(if active { p.primary } else { p.border_bright })
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if !this.running {
                                on_pick(this, chex);
                                cx.notify();
                            }
                        })),
                    cname,
                ));
            }
            row = row.child(dots);
            row
        };

        let show_highlight = cfg.animation == SubtitleAnimation::Karaoke
            || matches!(self.subtitle_style, SubtitleStyle::Capcut | SubtitleStyle::Karaoke);

        let text_colors = render_color_row(
            "sub-tc",
            "Text Color",
            SUBTITLE_TEXT_COLORS,
            cfg.text_color.0,
            |this, c| this.subtitle_config.text_color = BlurColor(c),
            cx,
        );
        let highlight_colors = render_color_row(
            "sub-hc",
            "Highlight",
            SUBTITLE_TEXT_COLORS,
            cfg.highlight_color.0,
            |this, c| this.subtitle_config.highlight_color = BlurColor(c),
            cx,
        );
        let outline_colors = render_color_row(
            "sub-oc",
            "Outline",
            SUBTITLE_BOX_COLORS,
            cfg.outline_color.0,
            |this, c| this.subtitle_config.outline_color = BlurColor(c),
            cx,
        );
        let box_colors = render_color_row(
            "sub-bc",
            "Box Color",
            SUBTITLE_BOX_COLORS,
            cfg.box_color.0,
            |this, c| {
                this.subtitle_config.box_color = BlurColor(c);
                if this.subtitle_config.box_opacity < 0.04 {
                    this.subtitle_config.box_opacity = 0.70;
                    this.subtitle_box = true;
                }
            },
            cx,
        );

        let chunk_label = if cfg.chunk_words == 0 {
            "Chunks: Off".to_string()
        } else {
            format!("Chunks: {}w", cfg.chunk_words)
        };

        div()
            .flex()
            .flex_col()
            // 1. Subtitle File Export & Soft CC Track
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("SUBTITLE FILE & TRACKS", p))
                    .child(
                        div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(4)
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
                            )
                            .child(
                                studio_segment_item(
                                    "sub-fmt-ass",
                                    ".ASS",
                                    self.subtitle_format == "ass",
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_format = "ass".into();
                                        cx.notify();
                                    }
                                })),
                            ),
                    )
                    .child(inspector_toggle_row(
                        "Soft CC Track (MP4)",
                        "Toggleable captions, zero re-encode",
                        studio_toggle("sub-soft-cc", self.soft_subtitles, self.running, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.soft_subtitles = !this.soft_subtitles;
                                    cx.notify();
                                }
                            })),
                        p,
                    ))
                    .child(inspector_toggle_row(
                        "Dual Language",
                        "Show Khmer + original source text",
                        studio_toggle("sub-dual-btn", self.dual_subtitles, self.running, p)
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    this.dual_subtitles = !this.dual_subtitles;
                                    cx.notify();
                                }
                            })),
                        p,
                    ))
                    .when(self.dual_subtitles, |d| {
                        d.child(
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
                                        "sub-dual-km-top",
                                        "Khmer Top",
                                        cfg.dual_order == DualSubtitleOrder::KmTop,
                                        self.running,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.subtitle_config.dual_order =
                                                DualSubtitleOrder::KmTop;
                                            cx.notify();
                                        }
                                    })),
                                )
                                .child(
                                    studio_segment_item(
                                        "sub-dual-src-top",
                                        "Source Top",
                                        cfg.dual_order == DualSubtitleOrder::SrcTop,
                                        self.running,
                                        p,
                                    )
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.running {
                                            this.subtitle_config.dual_order =
                                                DualSubtitleOrder::SrcTop;
                                            cx.notify();
                                        }
                                    })),
                                ),
                        )
                    }),
            )
            // 2. Burn-In Styling, Presets, Typography, Colors & Placement
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("BURN-IN & STYLING", p))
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
                    // Quick Burn-Only & Export .ASS buttons
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                studio_btn_icon(
                                    "sub-quick-burn-btn",
                                    if self.burning_subtitles_only {
                                        IconName::LoaderCircle
                                    } else {
                                        IconName::Download
                                    },
                                    if self.burning_subtitles_only {
                                        "Burning…"
                                    } else {
                                        "Quick Burn Video"
                                    },
                                    PillVariant::PrimaryGhost,
                                    self.running
                                        || self.burning_subtitles_only
                                        || !has_segs
                                        || !has_video,
                                    p,
                                )
                                .flex_1()
                                .h(px(24.0))
                                .justify_center()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.quick_burn_subtitles_now(cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "sub-exp-ass-btn",
                                    "Export .ASS",
                                    PillVariant::Default,
                                    self.running || !has_segs,
                                    p,
                                )
                                .h(px(24.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.export_subtitles_now("ass", cx);
                                })),
                            ),
                    )
                    // 8 Built-in Templates + Custom Saved Presets
                    .child(templates_grid)
                    .child(saved_presets_row)
                    // Placement (Bottom | Middle | Top | Custom) & Alignment (Left | Center | Right)
                    .child({
                        let mut pos_row = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(4)
                            .gap(px(2.0));
                        for pos_opt in SubtitlePosition::ALL {
                            pos_row = pos_row.child(
                                studio_segment_item(
                                    SharedString::from(format!("sub-pos-{}", pos_opt.as_str())),
                                    pos_opt.label(),
                                    self.subtitle_position == pos_opt,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_position = pos_opt;
                                        cx.notify();
                                    }
                                })),
                            );
                        }
                        pos_row
                    })
                    .child({
                        let mut align_row = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(3)
                            .gap(px(2.0));
                        for al in SubtitleAlign::ALL {
                            align_row = align_row.child(
                                studio_segment_item(
                                    SharedString::from(format!("sub-al-{}", al.as_str())),
                                    al.label(),
                                    cfg.align == al,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_config.align = al;
                                        cx.notify();
                                    }
                                })),
                            );
                        }
                        align_row
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .text_size(px(10.0))
                                    .text_color(p.text_dim)
                                    .child("Drag caption on video to place anywhere"),
                            )
                            .child(
                                studio_btn(
                                    "sub-safe-toggle",
                                    "Safe Zones",
                                    if self.show_safe_zones {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Subtle
                                    },
                                    false,
                                    p,
                                )
                                .h(px(20.0))
                                .text_size(px(10.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.show_safe_zones = !this.show_safe_zones;
                                    cx.notify();
                                })),
                            ),
                    )
                    // Font + Bold / Italic + Animation + Viral Chunks
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                studio_select(
                                    "sub-font-btn",
                                    cfg.font_name.clone(),
                                    self.active_menu == Some(ActiveMenu::SubFont),
                                    self.running,
                                    p,
                                )
                                .flex_1()
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(ActiveMenu::SubFont, ev.position(), cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "sub-bold-btn",
                                    "B",
                                    if cfg.bold {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    self.running,
                                    p,
                                )
                                .h(px(24.0))
                                .w(px(26.0))
                                .justify_center()
                                .font_weight(FontWeight::BOLD)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_config.bold = !this.subtitle_config.bold;
                                        cx.notify();
                                    }
                                })),
                            )
                            .child(
                                studio_btn(
                                    "sub-italic-btn",
                                    "I",
                                    if cfg.italic {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    self.running,
                                    p,
                                )
                                .h(px(24.0))
                                .w(px(26.0))
                                .justify_center()
                                .italic()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_config.italic = !this.subtitle_config.italic;
                                        cx.notify();
                                    }
                                })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                studio_select(
                                    "sub-anim-btn",
                                    format!("Anim: {}", cfg.animation.label()),
                                    self.active_menu == Some(ActiveMenu::SubAnimation),
                                    self.running,
                                    p,
                                )
                                .flex_1()
                                .on_click(cx.listener(|this, ev: &ClickEvent, _, cx| {
                                    this.toggle_menu_at(
                                        ActiveMenu::SubAnimation,
                                        ev.position(),
                                        cx,
                                    );
                                })),
                            )
                            .child(with_tooltip(
                                studio_btn(
                                    "sub-chunk-btn",
                                    chunk_label,
                                    if cfg.chunk_words > 0 {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Default
                                    },
                                    self.running,
                                    p,
                                )
                                .h(px(24.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    if !this.running {
                                        this.subtitle_config.chunk_words =
                                            match this.subtitle_config.chunk_words {
                                                0 => 2,
                                                2 => 3,
                                                3 => 4,
                                                _ => 0,
                                            };
                                        cx.notify();
                                    }
                                })),
                                "Viral short-form auto-chunking (2–4 words per cue)",
                            )),
                    )
                    // Color Palettes
                    .child(
                        div()
                            .p(px(8.0))
                            .rounded(px(8.0))
                            .bg(p.bg_elevated)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(text_colors)
                            .when(show_highlight, |d| d.child(highlight_colors))
                            .child(outline_colors)
                            .child(box_colors),
                    )
                    // Sliders Card (Size, Box Opacity, Outline, Shadow, Margin, Max Chars)
                    .child(
                        div()
                            .p(px(8.0))
                            .rounded(px(8.0))
                            .bg(p.bg_elevated)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(7.0))
                            // Font Size slider
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(p.text_muted)
                                                    .child("Font Size"),
                                            )
                                            .child(
                                                div()
                                                    .font_family(MONO_FONT_FAMILY)
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_main)
                                                    .child(format!("{} px", self.subtitle_font_size)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("sub-size-slider")
                                            .h(px(15.0))
                                            .w_full()
                                            .px(px(6.0))
                                            .flex()
                                            .items_center()
                                            .when(!self.running, |d| d.cursor_pointer())
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                                    if this.running {
                                                        return;
                                                    }
                                                    let b = this.sub_size_slider_bounds;
                                                    let w = f32::from(b.size.width).max(1.0);
                                                    let rel = ((f32::from(
                                                        ev.position.x - b.origin.x,
                                                    )) / w)
                                                        .clamp(0.0, 1.0)
                                                        as f64;
                                                    this.subtitle_font_size = (12.0 + rel * 52.0)
                                                        .round()
                                                        .clamp(12.0, 64.0)
                                                        as u32;
                                                    this.timeline_drag =
                                                        Some(TimelineDragKind::SubtitleSizeSlider);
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
                                                            .w(relative(sz_pct))
                                                            .rounded(px(999.0))
                                                            .bg(p.primary),
                                                    )
                                                    .child(
                                                        div()
                                                            .absolute()
                                                            .top(px(-4.0))
                                                            .left(relative(sz_pct))
                                                            .ml(px(-5.5))
                                                            .size(px(11.0))
                                                            .rounded(px(999.0))
                                                            .bg(p.text_main)
                                                            .border_1()
                                                            .border_color(p.bg_root),
                                                    )
                                                    .child(
                                                        canvas(
                                                            {
                                                                let entity =
                                                                    cx.entity().downgrade();
                                                                move |bounds, _window, cx| {
                                                                    if let Some(app) =
                                                                        entity.upgrade()
                                                                    {
                                                                        app.update(cx, |this, _| {
                                                                            this.sub_size_slider_bounds = bounds;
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
                            // Box Opacity slider
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(p.text_muted)
                                                    .child("Box Opacity"),
                                            )
                                            .child(
                                                div()
                                                    .font_family(MONO_FONT_FAMILY)
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if effective_box_op >= 0.04 {
                                                        p.primary
                                                    } else {
                                                        p.text_dim
                                                    })
                                                    .child(if effective_box_op < 0.04 {
                                                        "Off".to_string()
                                                    } else {
                                                        format!(
                                                            "{}%",
                                                            (effective_box_op * 100.0).round()
                                                                as u32
                                                        )
                                                    }),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("sub-boxop-slider")
                                            .h(px(15.0))
                                            .w_full()
                                            .px(px(6.0))
                                            .flex()
                                            .items_center()
                                            .when(!self.running, |d| d.cursor_pointer())
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                                    if this.running {
                                                        return;
                                                    }
                                                    let b = this.sub_box_opacity_slider_bounds;
                                                    let w = f32::from(b.size.width).max(1.0);
                                                    let rel = ((f32::from(
                                                        ev.position.x - b.origin.x,
                                                    )) / w)
                                                        .clamp(0.0, 1.0)
                                                        as f64;
                                                    let next =
                                                        (rel * 100.0).round().clamp(0.0, 100.0)
                                                            / 100.0;
                                                    this.subtitle_config.box_opacity = next;
                                                    this.subtitle_box = next >= 0.04;
                                                    this.timeline_drag = Some(
                                                        TimelineDragKind::SubtitleBoxOpacitySlider,
                                                    );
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
                                                            .w(relative(effective_box_op))
                                                            .rounded(px(999.0))
                                                            .bg(p.primary),
                                                    )
                                                    .child(
                                                        div()
                                                            .absolute()
                                                            .top(px(-4.0))
                                                            .left(relative(effective_box_op))
                                                            .ml(px(-5.5))
                                                            .size(px(11.0))
                                                            .rounded(px(999.0))
                                                            .bg(p.text_main)
                                                            .border_1()
                                                            .border_color(p.bg_root),
                                                    )
                                                    .child(
                                                        canvas(
                                                            {
                                                                let entity =
                                                                    cx.entity().downgrade();
                                                                move |bounds, _window, cx| {
                                                                    if let Some(app) =
                                                                        entity.upgrade()
                                                                    {
                                                                        app.update(cx, |this, _| {
                                                                            this.sub_box_opacity_slider_bounds = bounds;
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
                            // Outline Width + Shadow Depth side-by-side compact sliders
                            .child(
                                div()
                                    .grid()
                                    .grid_cols(2)
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_muted)
                                                            .child("Outline"),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_main)
                                                            .child(format!(
                                                                "{}px",
                                                                cfg.outline_width
                                                            )),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .id("sub-out-slider")
                                                    .h(px(14.0))
                                                    .w_full()
                                                    .px(px(5.0))
                                                    .flex()
                                                    .items_center()
                                                    .when(!self.running, |d| d.cursor_pointer())
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(
                                                            |this, ev: &MouseDownEvent, _, cx| {
                                                                if this.running {
                                                                    return;
                                                                }
                                                                let b =
                                                                    this.sub_outline_slider_bounds;
                                                                let w = f32::from(b.size.width)
                                                                    .max(1.0);
                                                                let rel = ((f32::from(
                                                                    ev.position.x - b.origin.x,
                                                                )) / w)
                                                                    .clamp(0.0, 1.0)
                                                                    as f64;
                                                                this.subtitle_config
                                                                    .outline_width =
                                                                    (rel * 8.0)
                                                                        .round()
                                                                        .clamp(0.0, 8.0)
                                                                        as u32;
                                                                this.timeline_drag = Some(
                                                                    TimelineDragKind::SubtitleOutlineSlider,
                                                                );
                                                                cx.notify();
                                                            },
                                                        ),
                                                    )
                                                    .child(
                                                        div()
                                                            .relative()
                                                            .w_full()
                                                            .h(px(3.5))
                                                            .rounded(px(999.0))
                                                            .bg(p.border_bright)
                                                            .child(
                                                                div()
                                                                    .h_full()
                                                                    .w(relative(out_pct))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.primary),
                                                            )
                                                            .child(
                                                                div()
                                                                    .absolute()
                                                                    .top(px(-3.5))
                                                                    .left(relative(out_pct))
                                                                    .ml(px(-5.0))
                                                                    .size(px(10.0))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.text_main)
                                                                    .border_1()
                                                                    .border_color(p.bg_root),
                                                            )
                                                            .child(
                                                                canvas(
                                                                    {
                                                                        let entity =
                                                                            cx.entity().downgrade();
                                                                        move |bounds, _window, cx| {
                                                                            if let Some(app) =
                                                                                entity.upgrade()
                                                                            {
                                                                                app.update(
                                                                                    cx,
                                                                                    |this, _| {
                                                                                        this.sub_outline_slider_bounds = bounds;
                                                                                    },
                                                                                );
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
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_muted)
                                                            .child("Shadow"),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_main)
                                                            .child(format!(
                                                                "{}px",
                                                                cfg.shadow_depth
                                                            )),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .id("sub-shd-slider")
                                                    .h(px(14.0))
                                                    .w_full()
                                                    .px(px(5.0))
                                                    .flex()
                                                    .items_center()
                                                    .when(!self.running, |d| d.cursor_pointer())
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(
                                                            |this, ev: &MouseDownEvent, _, cx| {
                                                                if this.running {
                                                                    return;
                                                                }
                                                                let b =
                                                                    this.sub_shadow_slider_bounds;
                                                                let w = f32::from(b.size.width)
                                                                    .max(1.0);
                                                                let rel = ((f32::from(
                                                                    ev.position.x - b.origin.x,
                                                                )) / w)
                                                                    .clamp(0.0, 1.0)
                                                                    as f64;
                                                                this.subtitle_config.shadow_depth =
                                                                    (rel * 6.0)
                                                                        .round()
                                                                        .clamp(0.0, 6.0)
                                                                        as u32;
                                                                this.timeline_drag = Some(
                                                                    TimelineDragKind::SubtitleShadowSlider,
                                                                );
                                                                cx.notify();
                                                            },
                                                        ),
                                                    )
                                                    .child(
                                                        div()
                                                            .relative()
                                                            .w_full()
                                                            .h(px(3.5))
                                                            .rounded(px(999.0))
                                                            .bg(p.border_bright)
                                                            .child(
                                                                div()
                                                                    .h_full()
                                                                    .w(relative(shd_pct))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.primary),
                                                            )
                                                            .child(
                                                                div()
                                                                    .absolute()
                                                                    .top(px(-3.5))
                                                                    .left(relative(shd_pct))
                                                                    .ml(px(-5.0))
                                                                    .size(px(10.0))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.text_main)
                                                                    .border_1()
                                                                    .border_color(p.bg_root),
                                                            )
                                                            .child(
                                                                canvas(
                                                                    {
                                                                        let entity =
                                                                            cx.entity().downgrade();
                                                                        move |bounds, _window, cx| {
                                                                            if let Some(app) =
                                                                                entity.upgrade()
                                                                            {
                                                                                app.update(
                                                                                    cx,
                                                                                    |this, _| {
                                                                                        this.sub_shadow_slider_bounds = bounds;
                                                                                    },
                                                                                );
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
                            // Margin V + Max Line Width side-by-side compact sliders
                            .child(
                                div()
                                    .grid()
                                    .grid_cols(2)
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_muted)
                                                            .child("Margin"),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_main)
                                                            .child(format!(
                                                                "{}px",
                                                                self.subtitle_margin_v
                                                            )),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .id("sub-mg-slider")
                                                    .h(px(14.0))
                                                    .w_full()
                                                    .px(px(5.0))
                                                    .flex()
                                                    .items_center()
                                                    .when(!self.running, |d| d.cursor_pointer())
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(
                                                            |this, ev: &MouseDownEvent, _, cx| {
                                                                if this.running {
                                                                    return;
                                                                }
                                                                let b =
                                                                    this.sub_margin_slider_bounds;
                                                                let w = f32::from(b.size.width)
                                                                    .max(1.0);
                                                                let rel = ((f32::from(
                                                                    ev.position.x - b.origin.x,
                                                                )) / w)
                                                                    .clamp(0.0, 1.0)
                                                                    as f64;
                                                                this.subtitle_margin_v =
                                                                    (4.0 + rel * 156.0)
                                                                        .round()
                                                                        .clamp(4.0, 160.0)
                                                                        as u32;
                                                                this.timeline_drag = Some(
                                                                    TimelineDragKind::SubtitleMarginSlider,
                                                                );
                                                                cx.notify();
                                                            },
                                                        ),
                                                    )
                                                    .child(
                                                        div()
                                                            .relative()
                                                            .w_full()
                                                            .h(px(3.5))
                                                            .rounded(px(999.0))
                                                            .bg(p.border_bright)
                                                            .child(
                                                                div()
                                                                    .h_full()
                                                                    .w(relative(mg_pct))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.primary),
                                                            )
                                                            .child(
                                                                div()
                                                                    .absolute()
                                                                    .top(px(-3.5))
                                                                    .left(relative(mg_pct))
                                                                    .ml(px(-5.0))
                                                                    .size(px(10.0))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.text_main)
                                                                    .border_1()
                                                                    .border_color(p.bg_root),
                                                            )
                                                            .child(
                                                                canvas(
                                                                    {
                                                                        let entity =
                                                                            cx.entity().downgrade();
                                                                        move |bounds, _window, cx| {
                                                                            if let Some(app) =
                                                                                entity.upgrade()
                                                                            {
                                                                                app.update(
                                                                                    cx,
                                                                                    |this, _| {
                                                                                        this.sub_margin_slider_bounds = bounds;
                                                                                    },
                                                                                );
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
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(3.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .child(
                                                        div()
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_muted)
                                                            .child("Wrap"),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(10.0))
                                                            .text_color(p.text_main)
                                                            .child(
                                                                if cfg.max_chars_per_line == 0 {
                                                                    "Auto".to_string()
                                                                } else {
                                                                    format!(
                                                                        "{}ch",
                                                                        cfg.max_chars_per_line
                                                                    )
                                                                },
                                                            ),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .id("sub-wrap-slider")
                                                    .h(px(14.0))
                                                    .w_full()
                                                    .px(px(5.0))
                                                    .flex()
                                                    .items_center()
                                                    .when(!self.running, |d| d.cursor_pointer())
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(
                                                            |this, ev: &MouseDownEvent, _, cx| {
                                                                if this.running {
                                                                    return;
                                                                }
                                                                let b = this
                                                                    .sub_max_chars_slider_bounds;
                                                                let w = f32::from(b.size.width)
                                                                    .max(1.0);
                                                                let rel = ((f32::from(
                                                                    ev.position.x - b.origin.x,
                                                                )) / w)
                                                                    .clamp(0.0, 1.0)
                                                                    as f64;
                                                                let raw = (rel * 60.0).round()
                                                                    as u32;
                                                                this.subtitle_config
                                                                    .max_chars_per_line =
                                                                    if raw < 16 {
                                                                        0
                                                                    } else {
                                                                        raw.min(60)
                                                                    };
                                                                this.timeline_drag = Some(
                                                                    TimelineDragKind::SubtitleMaxCharsSlider,
                                                                );
                                                                cx.notify();
                                                            },
                                                        ),
                                                    )
                                                    .child(
                                                        div()
                                                            .relative()
                                                            .w_full()
                                                            .h(px(3.5))
                                                            .rounded(px(999.0))
                                                            .bg(p.border_bright)
                                                            .child(
                                                                div()
                                                                    .h_full()
                                                                    .w(relative(wrap_pct))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.primary),
                                                            )
                                                            .child(
                                                                div()
                                                                    .absolute()
                                                                    .top(px(-3.5))
                                                                    .left(relative(wrap_pct))
                                                                    .ml(px(-5.0))
                                                                    .size(px(10.0))
                                                                    .rounded(px(999.0))
                                                                    .bg(p.text_main)
                                                                    .border_1()
                                                                    .border_color(p.bg_root),
                                                            )
                                                            .child(
                                                                canvas(
                                                                    {
                                                                        let entity =
                                                                            cx.entity().downgrade();
                                                                        move |bounds, _window, cx| {
                                                                            if let Some(app) =
                                                                                entity.upgrade()
                                                                            {
                                                                                app.update(
                                                                                    cx,
                                                                                    |this, _| {
                                                                                        this.sub_max_chars_slider_bounds = bounds;
                                                                                    },
                                                                                );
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
                            ),
                    )
                    .child(inspector_toggle_row(
                        "Per-Speaker Colors",
                        "Distinct caption color per speaker",
                        studio_toggle(
                            "sub-spk-colors",
                            cfg.per_speaker_colors,
                            self.running,
                            p,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            if !this.running {
                                this.subtitle_config.per_speaker_colors =
                                    !this.subtitle_config.per_speaker_colors;
                                cx.notify();
                            }
                        })),
                        p,
                    )),
            )
            // 3. Pro Timing & Cleanup Tools (Undoable)
            .child(
                div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(inspector_section_label("TIMING & CLEANUP TOOLS", p))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(p.text_muted)
                                    .child("Shift All Subtitles (Sync Offset)"),
                            )
                            .child(
                                div()
                                    .grid()
                                    .grid_cols(4)
                                    .gap(px(4.0))
                                    .child(
                                        studio_btn(
                                            "sub-shift-m500",
                                            "-0.5s",
                                            PillVariant::Default,
                                            self.running || !has_segs,
                                            p,
                                        )
                                        .h(px(23.0))
                                        .justify_center()
                                        .font_family(MONO_FONT_FAMILY)
                                        .text_size(px(10.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.shift_all_subtitles(-0.5, cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "sub-shift-m100",
                                            "-0.1s",
                                            PillVariant::Default,
                                            self.running || !has_segs,
                                            p,
                                        )
                                        .h(px(23.0))
                                        .justify_center()
                                        .font_family(MONO_FONT_FAMILY)
                                        .text_size(px(10.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.shift_all_subtitles(-0.1, cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "sub-shift-p100",
                                            "+0.1s",
                                            PillVariant::Default,
                                            self.running || !has_segs,
                                            p,
                                        )
                                        .h(px(23.0))
                                        .justify_center()
                                        .font_family(MONO_FONT_FAMILY)
                                        .text_size(px(10.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.shift_all_subtitles(0.1, cx);
                                        })),
                                    )
                                    .child(
                                        studio_btn(
                                            "sub-shift-p500",
                                            "+0.5s",
                                            PillVariant::Default,
                                            self.running || !has_segs,
                                            p,
                                        )
                                        .h(px(23.0))
                                        .justify_center()
                                        .font_family(MONO_FONT_FAMILY)
                                        .text_size(px(10.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.shift_all_subtitles(0.5, cx);
                                        })),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .grid()
                            .grid_cols(2)
                            .gap(px(5.0))
                            .child(
                                studio_btn(
                                    "sub-close-gaps",
                                    "Close Gaps (<0.25s)",
                                    PillVariant::Default,
                                    self.running || !has_segs,
                                    p,
                                )
                                .h(px(24.0))
                                .justify_center()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.close_all_subtitle_gaps(cx);
                                })),
                            )
                            .child(
                                studio_btn(
                                    "sub-auto-fmt",
                                    "Auto-Format Lines",
                                    PillVariant::Default,
                                    self.running || !has_segs,
                                    p,
                                )
                                .h(px(24.0))
                                .justify_center()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.auto_format_all_subtitles(cx);
                                })),
                            ),
                    ),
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
            // 2. Interactive Blur & Cover Masks (multi-mask, drag/resize/rotate)
            .child({
                let mask_count = self.blur_regions.len();
                let enabled_count = self.blur_regions.iter().filter(|r| r.enabled).count();
                let active_idx = self
                    .selected_blur_idx
                    .filter(|&i| i < mask_count)
                    .or_else(|| (mask_count > 0).then_some(0));

                let mut section = div()
                    .px(px(12.0))
                    .py(px(10.0))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    // Header + Insert / Draw / Clear actions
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
                                    .child(inspector_section_label("BLUR & COVER MASKS", p))
                                    .when(enabled_count > 0, |d| {
                                        d.child(studio_tag(
                                            format!("{enabled_count}"),
                                            p.primary,
                                            p.primary_bg,
                                            p.primary_border,
                                        ))
                                    }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.0))
                                    .child(
                                        studio_btn_icon(
                                            "blur-add-btn",
                                            IconName::Plus,
                                            "Blur",
                                            PillVariant::PrimaryGhost,
                                            self.running,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .px(px(7.0))
                                        .text_size(px(10.5))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.running {
                                                this.insert_blur_region(None, cx);
                                            }
                                        })),
                                    )
                                    .child(with_tooltip(
                                        studio_icon_btn_svg(
                                            "blur-draw-btn",
                                            IconName::Crosshair,
                                            if self.blur_draw_mode {
                                                PillVariant::Primary
                                            } else {
                                                PillVariant::Default
                                            },
                                            self.running,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .min_w(px(22.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            if !this.running {
                                                this.blur_draw_mode = !this.blur_draw_mode;
                                                if this.blur_draw_mode
                                                    && this.monitor_mode
                                                        != crate::ui::MonitorMode::Original
                                                {
                                                    this.set_monitor_mode(
                                                        crate::ui::MonitorMode::Original,
                                                        cx,
                                                    );
                                                }
                                                cx.notify();
                                            }
                                        })),
                                        "Draw blur box directly on video",
                                    ))
                                    .when(mask_count > 0, |d| {
                                        d.child(with_tooltip(
                                            studio_icon_btn_svg(
                                                "blur-clear-all",
                                                IconName::Trash,
                                                PillVariant::Subtle,
                                                self.running,
                                                p,
                                            )
                                            .h(px(22.0))
                                            .min_w(px(22.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if !this.running {
                                                    this.clear_all_blur_regions(cx);
                                                }
                                            })),
                                            "Remove all blur masks",
                                        ))
                                    }),
                            ),
                    );

                if mask_count == 0 {
                    let mut quick_grid = div().grid().grid_cols(2).gap(px(4.0));
                    for pre in BLUR_REGION_PRESETS {
                        let (x, y, w, h) = (pre.x, pre.y, pre.w, pre.h);
                        quick_grid = quick_grid.child(
                            studio_btn_icon(
                                SharedString::from(format!("blur-quick-{}", pre.key)),
                                IconName::Plus,
                                pre.label,
                                PillVariant::Default,
                                self.running,
                                p,
                            )
                            .h(px(24.0))
                            .justify_center()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if !this.running {
                                    this.insert_blur_region(
                                        Some(BlurRegion::from_rect(x, y, w, h)),
                                        cx,
                                    );
                                }
                            })),
                        );
                    }
                    section = section
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_dim)
                                .child("Insert a mask or draw directly on the video — drag to move, resize 8 handles, and rotate 360°."),
                        )
                        .child(quick_grid);
                } else {
                    // Compact mask layer list
                    let mut list = div().flex().flex_col().gap(px(4.0));
                    for (idx, r) in self.blur_regions.iter().copied().enumerate() {
                        let is_sel = active_idx == Some(idx);
                        let mode_lbl = match r.mode {
                            BlurMode::Solid => "Solid".to_string(),
                            other => format!("{} {}", other.label(), r.strength),
                        };
                        let opacity_pct_i = (r.opacity * 100.0).round() as u32;
                        let meta_lbl = if r.angle.abs() >= 0.05 {
                            format!("{opacity_pct_i}% · {:+.0}°", r.angle)
                        } else {
                            format!("{opacity_pct_i}%")
                        };

                        list = list.child(
                            div()
                                .id(SharedString::from(format!("blur-row-{idx}")))
                                .px(px(7.0))
                                .py(px(4.0))
                                .rounded(px(6.0))
                                .bg(if is_sel {
                                    p.primary_bg
                                } else {
                                    p.bg_elevated
                                })
                                .border_1()
                                .border_color(if is_sel {
                                    p.primary_border
                                } else {
                                    p.border
                                })
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(6.0))
                                .cursor_pointer()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.selected_blur_idx = Some(idx);
                                    if this.monitor_mode != crate::ui::MonitorMode::Original {
                                        this.set_monitor_mode(
                                            crate::ui::MonitorMode::Original,
                                            cx,
                                        );
                                    }
                                    cx.notify();
                                }))
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .items_center()
                                        .gap(px(6.0))
                                        // Enable/disable dot toggle
                                        .child(
                                            div()
                                                .id(SharedString::from(format!("blur-en-{idx}")))
                                                .size(px(14.0))
                                                .rounded(px(999.0))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .cursor_pointer()
                                                .hover(|s| s.bg(p.bg_hover))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cx.stop_propagation();
                                                    if !this.running {
                                                        if let Some(m) =
                                                            this.blur_regions.get_mut(idx)
                                                        {
                                                            m.enabled = !m.enabled;
                                                            cx.notify();
                                                        }
                                                    }
                                                }))
                                                .child(
                                                    div()
                                                        .size(px(7.0))
                                                        .rounded(px(999.0))
                                                        .bg(if r.enabled {
                                                            p.primary
                                                        } else {
                                                            p.border_bright
                                                        }),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.0))
                                                .font_weight(if is_sel {
                                                    FontWeight::SEMIBOLD
                                                } else {
                                                    FontWeight::MEDIUM
                                                })
                                                .text_color(if r.enabled {
                                                    p.text_main
                                                } else {
                                                    p.text_dim
                                                })
                                                .whitespace_nowrap()
                                                .child(format!("#{} {}", idx + 1, mode_lbl)),
                                        )
                                        .child(
                                            div()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(9.5))
                                                .text_color(p.text_dim)
                                                .whitespace_nowrap()
                                                .child(meta_lbl),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(2.0))
                                        .child(with_tooltip(
                                            studio_icon_btn_svg(
                                                SharedString::from(format!("blur-dup-{idx}")),
                                                IconName::Layers,
                                                PillVariant::Subtle,
                                                self.running,
                                                p,
                                            )
                                            .h(px(20.0))
                                            .min_w(px(20.0))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                if !this.running {
                                                    this.duplicate_blur_region(idx, cx);
                                                }
                                            })),
                                            "Duplicate mask",
                                        ))
                                        .child(with_tooltip(
                                            studio_icon_btn_svg(
                                                SharedString::from(format!("blur-del-{idx}")),
                                                IconName::Trash,
                                                PillVariant::Subtle,
                                                self.running,
                                                p,
                                            )
                                            .h(px(20.0))
                                            .min_w(px(20.0))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                if !this.running {
                                                    this.delete_blur_region(idx, cx);
                                                }
                                            })),
                                            "Delete mask",
                                        )),
                                ),
                        );
                    }
                    section = section.child(list);

                    // Selected mask detail editor
                    if let Some(sel_idx) = active_idx {
                        let r = self.blur_regions[sel_idx];

                        // Presets row (4 columns)
                        let mut presets_row = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(2)
                            .gap(px(2.0));
                        for pre in BLUR_REGION_PRESETS {
                            let (x, y, w, h) = (pre.x, pre.y, pre.w, pre.h);
                            let active = (r.x - x).abs() < 0.02
                                && (r.y - y).abs() < 0.02
                                && (r.w - w).abs() < 0.02
                                && (r.h - h).abs() < 0.02
                                && r.angle.abs() < 0.5;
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
                                        if let Some(m) = this.blur_regions.get_mut(sel_idx) {
                                            m.x = x;
                                            m.y = y;
                                            m.w = w;
                                            m.h = h;
                                            m.angle = 0.0;
                                            m.enabled = true;
                                            this.selected_blur_idx = Some(sel_idx);
                                            cx.notify();
                                        }
                                    }
                                })),
                            );
                        }

                        let strength_pct =
                            ((r.strength.clamp(4, 36) - 4) as f32 / 32.0).clamp(0.0, 1.0);
                        let opacity_pct =
                            (((r.opacity.clamp(0.05, 1.0) - 0.05) / 0.95) as f32).clamp(0.0, 1.0);
                        let feather_pct = ((r.feather.min(40)) as f32 / 40.0).clamp(0.0, 1.0);
                        let angle_pct =
                            (((r.angle.clamp(-180.0, 180.0) + 180.0) / 360.0) as f32)
                                .clamp(0.0, 1.0);

                        // 4-way Style selector (Gaussian | Mosaic | Box | Solid)
                        let mut mode_row = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(4)
                            .gap(px(2.0));
                        for mode_opt in BlurMode::ALL {
                            mode_row = mode_row.child(
                                studio_segment_item(
                                    SharedString::from(format!("blur-mode-{}", mode_opt.label())),
                                    mode_opt.label(),
                                    r.mode == mode_opt,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        if let Some(m) = this.blur_regions.get_mut(sel_idx) {
                                            m.mode = mode_opt;
                                            cx.notify();
                                        }
                                    }
                                })),
                            );
                        }

                        // 3-way Shape selector (Rect | Rounded | Ellipse)
                        let mut shape_row = div()
                            .w_full()
                            .p(px(2.0))
                            .rounded(px(7.0))
                            .bg(p.bg_segmented)
                            .border_1()
                            .border_color(p.border)
                            .grid()
                            .grid_cols(3)
                            .gap(px(2.0));
                        for shape_opt in BlurShape::ALL {
                            shape_row = shape_row.child(
                                studio_segment_item(
                                    SharedString::from(format!("blur-shape-{}", shape_opt.label())),
                                    shape_opt.label(),
                                    r.shape == shape_opt,
                                    self.running,
                                    p,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if !this.running {
                                        if let Some(m) = this.blur_regions.get_mut(sel_idx) {
                                            m.shape = shape_opt;
                                            cx.notify();
                                        }
                                    }
                                })),
                            );
                        }

                        let mut detail = div()
                            .p(px(8.0))
                            .rounded(px(8.0))
                            .bg(p.bg_elevated)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(mode_row)
                            .child(shape_row);

                        // Solid Cover color swatches (only in Solid mode)
                        if r.mode == BlurMode::Solid {
                            let mut swatches = div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .text_color(p.text_muted)
                                        .child("Fill Color"),
                                );
                            let mut palette_row = div().flex().items_center().gap(px(5.0));
                            for &(cname, chex) in BLUR_SOLID_COLORS {
                                let is_cur = r.color.0 == chex;
                                palette_row = palette_row.child(with_tooltip(
                                    div()
                                        .id(SharedString::from(format!("blur-col-{chex:06x}")))
                                        .size(px(18.0))
                                        .rounded(px(999.0))
                                        .bg(rgb(chex))
                                        .border_2()
                                        .border_color(if is_cur {
                                            p.primary
                                        } else {
                                            p.border_bright
                                        })
                                        .cursor_pointer()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            if !this.running {
                                                if let Some(m) = this.blur_regions.get_mut(sel_idx)
                                                {
                                                    m.color = BlurColor(chex);
                                                    cx.notify();
                                                }
                                            }
                                        })),
                                    cname,
                                ));
                            }
                            swatches = swatches.child(palette_row);
                            detail = detail.child(swatches);
                        }

                        // Strength / Pixel Size slider (Gaussian, Mosaic, Box modes)
                        if r.mode != BlurMode::Solid {
                            let str_label = match r.mode {
                                BlurMode::Mosaic => "Pixel Size",
                                BlurMode::Box => "Box Radius",
                                _ => "Blur Strength",
                            };
                            detail = detail.child(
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
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child(str_label),
                                            )
                                            .child(
                                                div()
                                                    .font_family(MONO_FONT_FAMILY)
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_main)
                                                    .child(format!("{} px", r.strength)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("blur-strength-slider")
                                            .h(px(16.0))
                                            .w_full()
                                            .px(px(6.0))
                                            .flex()
                                            .items_center()
                                            .when(!self.running, |d| d.cursor_pointer())
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                                    if this.running {
                                                        return;
                                                    }
                                                    let b = this.blur_strength_slider_bounds;
                                                    let w = f32::from(b.size.width).max(1.0);
                                                    let rel = ((f32::from(
                                                        ev.position.x - b.origin.x,
                                                    )) / w)
                                                        .clamp(0.0, 1.0)
                                                        as f64;
                                                    let next = (4.0 + rel * 32.0)
                                                        .round()
                                                        .clamp(4.0, 36.0)
                                                        as u32;
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.strength = next;
                                                    }
                                                    this.timeline_drag = Some(
                                                        TimelineDragKind::BlurStrengthSlider {
                                                            idx: sel_idx,
                                                        },
                                                    );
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
                                                            .w(relative(strength_pct))
                                                            .rounded(px(999.0))
                                                            .bg(p.primary),
                                                    )
                                                    .child(
                                                        div()
                                                            .absolute()
                                                            .top(px(-4.0))
                                                            .left(relative(strength_pct))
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
                                                                let entity =
                                                                    cx.entity().downgrade();
                                                                move |bounds, _window, cx| {
                                                                    if let Some(app) =
                                                                        entity.upgrade()
                                                                    {
                                                                        app.update(cx, |this, _| {
                                                                            this.blur_strength_slider_bounds = bounds;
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
                            );
                        }

                        // Opacity slider (5%–100%, applies to ALL styles)
                        detail = detail.child(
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
                                                .text_size(px(11.0))
                                                .text_color(p.text_muted)
                                                .child("Opacity"),
                                        )
                                        .child(
                                            div()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(11.0))
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(p.text_main)
                                                .child(format!(
                                                    "{}%",
                                                    (r.opacity * 100.0).round() as u32
                                                )),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("blur-opacity-slider")
                                        .h(px(16.0))
                                        .w_full()
                                        .px(px(6.0))
                                        .flex()
                                        .items_center()
                                        .when(!self.running, |d| d.cursor_pointer())
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                                if this.running {
                                                    return;
                                                }
                                                let b = this.blur_opacity_slider_bounds;
                                                let w = f32::from(b.size.width).max(1.0);
                                                let rel = ((f32::from(
                                                    ev.position.x - b.origin.x,
                                                )) / w)
                                                    .clamp(0.0, 1.0)
                                                    as f64;
                                                let next = ((0.05 + rel * 0.95) * 100.0)
                                                    .round()
                                                    .clamp(5.0, 100.0)
                                                    / 100.0;
                                                if let Some(m) = this.blur_regions.get_mut(sel_idx)
                                                {
                                                    m.opacity = next;
                                                }
                                                this.timeline_drag = Some(
                                                    TimelineDragKind::BlurOpacitySlider {
                                                        idx: sel_idx,
                                                    },
                                                );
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
                                                        .w(relative(opacity_pct))
                                                        .rounded(px(999.0))
                                                        .bg(p.primary),
                                                )
                                                .child(
                                                    div()
                                                        .absolute()
                                                        .top(px(-4.0))
                                                        .left(relative(opacity_pct))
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
                                                                if let Some(app) = entity.upgrade()
                                                                {
                                                                    app.update(cx, |this, _| {
                                                                        this.blur_opacity_slider_bounds = bounds;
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
                        );

                        // Edge Feather slider (0–40 px soft edge blending)
                        detail = detail.child(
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
                                                .text_size(px(11.0))
                                                .text_color(p.text_muted)
                                                .child("Edge Feather"),
                                        )
                                        .child(
                                            div()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(11.0))
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(if r.feather > 0 {
                                                    p.primary
                                                } else {
                                                    p.text_main
                                                })
                                                .child(if r.feather == 0 {
                                                    "Hard".to_string()
                                                } else {
                                                    format!("{} px", r.feather)
                                                }),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("blur-feather-slider")
                                        .h(px(16.0))
                                        .w_full()
                                        .px(px(6.0))
                                        .flex()
                                        .items_center()
                                        .when(!self.running, |d| d.cursor_pointer())
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                                if this.running {
                                                    return;
                                                }
                                                let b = this.blur_feather_slider_bounds;
                                                let w = f32::from(b.size.width).max(1.0);
                                                let rel = ((f32::from(
                                                    ev.position.x - b.origin.x,
                                                )) / w)
                                                    .clamp(0.0, 1.0)
                                                    as f64;
                                                let next = (rel * 40.0).round().clamp(0.0, 40.0)
                                                    as u32;
                                                if let Some(m) = this.blur_regions.get_mut(sel_idx)
                                                {
                                                    m.feather = next;
                                                }
                                                this.timeline_drag = Some(
                                                    TimelineDragKind::BlurFeatherSlider {
                                                        idx: sel_idx,
                                                    },
                                                );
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
                                                        .w(relative(feather_pct))
                                                        .rounded(px(999.0))
                                                        .bg(p.primary),
                                                )
                                                .child(
                                                    div()
                                                        .absolute()
                                                        .top(px(-4.0))
                                                        .left(relative(feather_pct))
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
                                                                if let Some(app) = entity.upgrade()
                                                                {
                                                                    app.update(cx, |this, _| {
                                                                        this.blur_feather_slider_bounds = bounds;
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
                        );

                        // Presets row
                        detail = detail.child(presets_row);

                        // Rotation slider (-180°..+180°) + quick step buttons
                        detail = detail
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
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child("Rotation"),
                                            )
                                            .child(
                                                div()
                                                    .font_family(MONO_FONT_FAMILY)
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if r.angle.abs() >= 0.05 {
                                                        p.primary
                                                    } else {
                                                        p.text_main
                                                    })
                                                    .child(format!("{:+.1}°", r.angle)),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("blur-angle-slider")
                                            .h(px(16.0))
                                            .w_full()
                                            .px(px(6.0))
                                            .flex()
                                            .items_center()
                                            .when(!self.running, |d| d.cursor_pointer())
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                                    if this.running {
                                                        return;
                                                    }
                                                    let b = this.blur_angle_slider_bounds;
                                                    let w = f32::from(b.size.width).max(1.0);
                                                    let rel = ((f32::from(
                                                        ev.position.x - b.origin.x,
                                                    )) / w)
                                                        .clamp(0.0, 1.0)
                                                        as f64;
                                                    let raw = -180.0 + rel * 360.0;
                                                    let next = snap_blur_angle(
                                                        raw,
                                                        ev.modifiers.shift,
                                                        ev.modifiers.alt,
                                                    );
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.angle = next;
                                                    }
                                                    this.timeline_drag = Some(
                                                        TimelineDragKind::BlurAngleSlider {
                                                            idx: sel_idx,
                                                        },
                                                    );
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
                                                    // 0° center reference tick
                                                    .child(
                                                        div()
                                                            .absolute()
                                                            .top(px(-2.0))
                                                            .left(relative(0.5))
                                                            .w(px(1.5))
                                                            .h(px(8.0))
                                                            .bg(p.text_dim),
                                                    )
                                                    .child(
                                                        div()
                                                            .absolute()
                                                            .top(px(-4.0))
                                                            .left(relative(angle_pct))
                                                            .ml(px(-6.0))
                                                            .size(px(12.0))
                                                            .rounded(px(999.0))
                                                            .bg(p.primary)
                                                            .border_1()
                                                            .border_color(p.text_main),
                                                    )
                                                    .child(
                                                        canvas(
                                                            {
                                                                let entity =
                                                                    cx.entity().downgrade();
                                                                move |bounds, _window, cx| {
                                                                    if let Some(app) =
                                                                        entity.upgrade()
                                                                    {
                                                                        app.update(cx, |this, _| {
                                                                            this.blur_angle_slider_bounds = bounds;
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
                                    .child(
                                        div()
                                            .grid()
                                            .grid_cols(5)
                                            .gap(px(3.0))
                                            .child(
                                                studio_btn(
                                                    "blur-rot-m45",
                                                    "-45°",
                                                    PillVariant::Subtle,
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .justify_center()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(10.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.angle = wrap_blur_angle(m.angle - 45.0);
                                                        cx.notify();
                                                    }
                                                })),
                                            )
                                            .child(
                                                studio_btn(
                                                    "blur-rot-m15",
                                                    "-15°",
                                                    PillVariant::Subtle,
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .justify_center()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(10.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.angle = wrap_blur_angle(m.angle - 15.0);
                                                        cx.notify();
                                                    }
                                                })),
                                            )
                                            .child(
                                                studio_btn(
                                                    "blur-rot-zero",
                                                    "0°",
                                                    if r.angle.abs() < 0.05 {
                                                        PillVariant::PrimaryGhost
                                                    } else {
                                                        PillVariant::Default
                                                    },
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .justify_center()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(10.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.angle = 0.0;
                                                        cx.notify();
                                                    }
                                                })),
                                            )
                                            .child(
                                                studio_btn(
                                                    "blur-rot-p15",
                                                    "+15°",
                                                    PillVariant::Subtle,
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .justify_center()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(10.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.angle = wrap_blur_angle(m.angle + 15.0);
                                                        cx.notify();
                                                    }
                                                })),
                                            )
                                            .child(
                                                studio_btn(
                                                    "blur-rot-p45",
                                                    "+45°",
                                                    PillVariant::Subtle,
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(21.0))
                                                .justify_center()
                                                .font_family(MONO_FONT_FAMILY)
                                                .text_size(px(10.0))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if let Some(m) =
                                                        this.blur_regions.get_mut(sel_idx)
                                                    {
                                                        m.angle = wrap_blur_angle(m.angle + 45.0);
                                                        cx.notify();
                                                    }
                                                })),
                                            ),
                                    ),
                            )
                            // Invert Mask toggle (blur everything outside shape instead of inside)
                            .child(inspector_toggle_row(
                                "Invert Mask",
                                "Blur outside shape (spotlight focus)",
                                studio_toggle("tog-blur-invert", r.invert, self.running, p)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        if !this.running {
                                            if let Some(m) = this.blur_regions.get_mut(sel_idx) {
                                                m.invert = !m.invert;
                                                cx.notify();
                                            }
                                        }
                                    })),
                                p,
                            ))
                            // Active Time Range (Optional In / Out window at playhead)
                            .child({
                                let has_time_window =
                                    r.start_time.is_some() || r.end_time.is_some();
                                let time_summary = match (r.start_time, r.end_time) {
                                    (Some(s), Some(e)) => format!(
                                        "{} → {}",
                                        format_timecode_padded(s),
                                        format_timecode_padded(e)
                                    ),
                                    (Some(s), None) => {
                                        format!("{} → End", format_timecode_padded(s))
                                    }
                                    (None, Some(e)) => {
                                        format!("0:00.0 → {}", format_timecode_padded(e))
                                    }
                                    (None, None) => "Full Video".to_string(),
                                };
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
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child("Active Time"),
                                            )
                                            .child(
                                                div()
                                                    .font_family(MONO_FONT_FAMILY)
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if has_time_window {
                                                        p.primary
                                                    } else {
                                                        p.text_dim
                                                    })
                                                    .child(time_summary),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .grid()
                                            .grid_cols(3)
                                            .gap(px(4.0))
                                            .child(
                                                studio_btn(
                                                    "blur-time-in",
                                                    "Set In",
                                                    if r.start_time.is_some() {
                                                        PillVariant::PrimaryGhost
                                                    } else {
                                                        PillVariant::Default
                                                    },
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(22.0))
                                                .justify_center()
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !this.running {
                                                        let t = (this.current_time.max(0.0) * 100.0)
                                                            .round()
                                                            / 100.0;
                                                        if let Some(m) =
                                                            this.blur_regions.get_mut(sel_idx)
                                                        {
                                                            m.start_time = Some(t);
                                                            if m.end_time
                                                                .map(|e| e <= t)
                                                                .unwrap_or(false)
                                                            {
                                                                m.end_time = None;
                                                            }
                                                            cx.notify();
                                                        }
                                                    }
                                                })),
                                            )
                                            .child(
                                                studio_btn(
                                                    "blur-time-out",
                                                    "Set Out",
                                                    if r.end_time.is_some() {
                                                        PillVariant::PrimaryGhost
                                                    } else {
                                                        PillVariant::Default
                                                    },
                                                    self.running,
                                                    p,
                                                )
                                                .h(px(22.0))
                                                .justify_center()
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !this.running {
                                                        let t = (this.current_time.max(0.0) * 100.0)
                                                            .round()
                                                            / 100.0;
                                                        if let Some(m) =
                                                            this.blur_regions.get_mut(sel_idx)
                                                        {
                                                            m.end_time = Some(t);
                                                            if m.start_time
                                                                .map(|s| s >= t)
                                                                .unwrap_or(false)
                                                            {
                                                                m.start_time = None;
                                                            }
                                                            cx.notify();
                                                        }
                                                    }
                                                })),
                                            )
                                            .child(
                                                studio_btn(
                                                    "blur-time-all",
                                                    "Full",
                                                    PillVariant::Subtle,
                                                    self.running || !has_time_window,
                                                    p,
                                                )
                                                .h(px(22.0))
                                                .justify_center()
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    if !this.running {
                                                        if let Some(m) =
                                                            this.blur_regions.get_mut(sel_idx)
                                                        {
                                                            m.start_time = None;
                                                            m.end_time = None;
                                                            cx.notify();
                                                        }
                                                    }
                                                })),
                                            ),
                                    )
                            })
                            .child(
                                div()
                                    .text_size(px(10.0))
                                    .text_color(p.text_dim)
                                    .child("Drag mask on video to move · corners/edges resize (Shift: aspect) · top knob rotates (double-click: 0°)."),
                            );

                        section = section.child(detail);
                    }
                }

                section
            })
    }

    fn render_timeline_panel(
        &self,
        p: &StudioPalette,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let total_dur = self.total_timeline_duration();
        let px_per_sec = self.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
        let measured_vp_w = f32::from(self.timeline_viewport_bounds.size.width).max(640.0);
        let media_width = ((total_dur as f32) * px_per_sec).ceil();
        let track_width = media_width.max(measured_vp_w);
        let max_ruler_sec = ((track_width / px_per_sec).ceil() as f64).max(total_dur);
        let playhead_x = (self.current_time as f32) * px_per_sec;
        let speakers = self.script_metrics().speakers;
        let has_segments = !self.segments.is_empty();
        let has_video = !self.video_path.trim().is_empty();

        // Viewport culling window (with overscan so scrolling feels seamless)
        let scroll_x = (-f32::from(self.timeline_scroll_handle.offset().x)).max(0.0);
        let viewport_w = measured_vp_w;
        let overscan = 260.0_f32;
        let vis_left = (scroll_x - overscan).max(0.0);
        let vis_right = (scroll_x + viewport_w + overscan).min(track_width);

        // Adaptive major tick interval + subdivisions
        let (tick_step, sub_divs): (usize, usize) = if px_per_sec >= 140.0 {
            (1, 4) // major 1s, minor 0.25s
        } else if px_per_sec >= 80.0 {
            (1, 2) // major 1s, minor 0.5s
        } else if px_per_sec >= 42.0 {
            (2, 4) // major 2s, minor 0.5s
        } else if px_per_sec >= 22.0 {
            (5, 5) // major 5s, minor 1s
        } else {
            (10, 5) // major 10s, minor 2s
        };

        let first_tick = (((vis_left / px_per_sec).floor() as usize) / tick_step) * tick_step;

        let peaks = self.waveform_peaks.clone();
        let wf_dur = if self.waveform_duration > 0.05 {
            self.waveform_duration
        } else if self.video_duration > 0.05 {
            self.video_duration
        } else {
            total_dur
        };
        let wf_color = p.waveform;
        let wf_muted = self.bg_volume <= 0.001;
        let is_dark = p.is_dark;
        let primary_color = p.primary;
        let playhead_color = p.playhead;
        let cut_fill = p.cut_fill;
        let ruler_text = p.text_dim;

        // Active clip range (highlighted gently across waveform lane for visual lip-sync alignment)
        let active_clip_range: Option<(f32, f32)> = self.active_index.and_then(|idx| {
            self.segments
                .get(idx)
                .map(|s| ((s.start.max(0.0) as f32) * px_per_sec, (s.end.max(s.start) as f32) * px_per_sec))
        });

        // --- 1. Precision Ruler (GPU major + minor ticks + culled timecodes) ---
        let ruler_tick_canvas = canvas(
            |_bounds, _window, _cx| {},
            move |bounds, _, window, _cx| {
                let h = f32::from(bounds.size.height);
                let major_col = color_with_alpha(if is_dark { 0xa1a1aa } else { 0x64748b }, 0.42);
                let minor_col = color_with_alpha(if is_dark { 0x71717a } else { 0x94a3b8 }, 0.28);
                let mut gt = first_tick;
                while (gt as f64) <= max_ruler_sec {
                    let rx = (gt as f32) * px_per_sec;
                    if rx > vis_right {
                        break;
                    }
                    let gx = bounds.origin.x + px(rx);
                    window.paint_quad(fill(
                        Bounds::new(point(gx, bounds.origin.y + px(h - 9.0)), size(px(1.0), px(9.0))),
                        major_col,
                    ));
                    if sub_divs > 1 {
                        let sub_step = (tick_step as f32) * px_per_sec / (sub_divs as f32);
                        for s in 1..sub_divs {
                            let sx = rx + (s as f32) * sub_step;
                            if sx > vis_right || sx > track_width {
                                break;
                            }
                            let tick_h = if sub_divs == 4 && s == 2 { 6.0 } else { 4.0 };
                            window.paint_quad(fill(
                                Bounds::new(
                                    point(bounds.origin.x + px(sx), bounds.origin.y + px(h - tick_h)),
                                    size(px(1.0), px(tick_h)),
                                ),
                                minor_col,
                            ));
                        }
                    }
                    gt += tick_step;
                }
            },
        )
        .absolute()
        .inset_0();

        let mut ruler = div()
            .relative()
            .w(px(track_width))
            .h(px(TL_RULER_H))
            .flex_shrink_0()
            .border_b_1()
            .border_color(p.border)
            .bg(p.bg_root)
            .child(ruler_tick_canvas);

        let mut t = first_tick;
        while (t as f64) <= max_ruler_sec {
            let x = (t as f32) * px_per_sec;
            if x > vis_right {
                break;
            }
            ruler = ruler.child(
                div()
                    .absolute()
                    .left(px(x + 4.0))
                    .top(px(3.0))
                    .font_family(MONO_FONT_FAMILY)
                    .text_size(px(9.5))
                    .text_color(ruler_text)
                    .child(format_ruler_time(t as f64)),
            );
            t += tick_step;
        }

        // --- 2. A1 · DUB Clips Lane (with grid canvas + Premiere NLE clip blocks) ---
        let clips_grid_canvas = canvas(
            |_bounds, _window, _cx| {},
            move |bounds, _, window, _cx| {
                let grid_col = color_with_alpha(if is_dark { 0x71717a } else { 0x94a3b8 }, 0.14);
                let mut gt = first_tick;
                while (gt as f64) <= max_ruler_sec {
                    let rx = (gt as f32) * px_per_sec;
                    if rx > vis_right {
                        break;
                    }
                    let gx = bounds.origin.x + px(rx);
                    window.paint_quad(fill(
                        Bounds::new(point(gx, bounds.origin.y), size(px(1.0), bounds.size.height)),
                        grid_col,
                    ));
                    gt += tick_step;
                }
            },
        )
        .absolute()
        .inset_0();

        let mut clips_lane = div()
            .relative()
            .w(px(track_width))
            .h(px(TL_CLIPS_H))
            .flex_shrink_0()
            .bg(p.bg_elevated)
            .border_b_1()
            .border_color(p.border)
            .child(clips_grid_canvas);

        if self.segments.is_empty() {
            clips_lane = clips_lane.child(
                div()
                    .size_full()
                    .flex()
                    .items_center()
                    .px(px(14.0))
                    .text_size(px(11.5))
                    .text_color(p.text_dim)
                    .child("Run \"Create Transcript\" or load JSON to populate interactive Khmer dubbing clips"),
            );
        } else {
            for (idx, seg) in self.segments.iter().enumerate() {
                let left = (seg.start.max(0.0) as f32) * px_per_sec;
                let width = (((seg.end - seg.start).max(0.0) as f32) * px_per_sec).max(20.0);
                // Cull clips outside visible horizontal scroll window (always keep active clip mounted)
                let is_active = self.active_index == Some(idx);
                if !is_active && (left + width < vis_left || left > vis_right) {
                    continue;
                }
                let pal = get_speaker_palette(&seg.speaker, &speakers);
                let preview = self.preview_meta.get(&idx);
                let warn = get_segment_warning(seg, preview, self.segments.get(idx + 1));

                let accent_bar: Hsla = rgb(pal.border).into();
                let clip_bg = if is_active {
                    if p.is_dark {
                        color_with_alpha(pal.bg_dark, (pal.bg_dark_alpha + 0.16).min(0.65))
                    } else {
                        color_with_alpha(pal.bg_light, (pal.bg_light_alpha + 0.14).min(0.95))
                    }
                } else if p.is_dark {
                    color_with_alpha(pal.bg_dark, pal.bg_dark_alpha)
                } else {
                    color_with_alpha(pal.bg_light, pal.bg_light_alpha)
                };
                let clip_border: Hsla = if is_active {
                    p.primary
                } else if warn.is_some() {
                    p.warning
                } else {
                    color_with_alpha(pal.border, 0.72)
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

                // Bottom TTS sync-fit indicator color
                let fit_bar_color: Option<Hsla> = preview.map(|pr| {
                    let slot = (end_s - start_s).max(0.1);
                    if pr.duration > slot + 0.18 || pr.tempo > 1.45 {
                        p.error
                    } else if pr.tempo > 1.18 {
                        p.warning
                    } else {
                        p.success
                    }
                });

                let spk_short = seg.speaker.replace("SPEAKER_", "S");
                let show_two_row = width >= 54.0;
                let handle_grip = color_with_alpha(if p.is_dark { 0xffffff } else { 0x0f172a }, 0.35);

                clips_lane = clips_lane.child(
                    div()
                        .id(SharedString::from(format!("tl-clip-{idx}")))
                        .absolute()
                        .left(px(left))
                        .top(px(4.0))
                        .w(px(width))
                        .h(px(TL_CLIPS_H - 8.0))
                        .rounded(px(5.0))
                        .bg(clip_bg)
                        .when(is_active, |d| d.border_2().border_color(clip_border))
                        .when(!is_active, |d| d.border_1().border_color(clip_border))
                        .text_color(clip_text)
                        .overflow_hidden()
                        .cursor_grab()
                        .flex()
                        .items_stretch()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                                cx.stop_propagation();
                                this.select_segment(idx, window, cx);
                                this.seek_video(start_s, cx);
                                if ev.click_count >= 2 && !this.running {
                                    this.preview_segment(idx, cx);
                                    return;
                                }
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
                        // Left speaker accent stripe + trim handle
                        .child(
                            div()
                                .id(SharedString::from(format!("tl-trim-l-{idx}")))
                                .relative()
                                .w(px(7.0))
                                .h_full()
                                .flex_shrink_0()
                                .cursor_col_resize()
                                .flex()
                                .items_center()
                                .justify_center()
                                .hover(|s| s.bg(color_with_alpha(0xffffff, 0.24)))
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
                                )
                                .child(
                                    div()
                                        .absolute()
                                        .left_0()
                                        .top_0()
                                        .bottom_0()
                                        .w(px(3.0))
                                        .bg(accent_bar),
                                )
                                .when(is_active, |d| {
                                    d.child(
                                        div()
                                            .ml(px(2.0))
                                            .w(px(1.5))
                                            .h(px(12.0))
                                            .rounded(px(1.0))
                                            .bg(handle_grip),
                                    )
                                }),
                        )
                        // Clip body (Premiere two-tier header + Khmer caption + bottom fit bar)
                        .child(
                            div()
                                .relative()
                                .flex_1()
                                .min_w_0()
                                .h_full()
                                .px(px(3.0))
                                .py(px(2.0))
                                .flex()
                                .flex_col()
                                .justify_center()
                                .gap(px(1.0))
                                .when(show_two_row, |d| {
                                    d.child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(4.0))
                                                    .min_w_0()
                                                    .overflow_hidden()
                                                    .child(
                                                        div()
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(9.0))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .opacity(0.82)
                                                            .child(format!("#{}", idx + 1)),
                                                    )
                                                    .when(width >= 112.0, |d| {
                                                        d.child(
                                                            div()
                                                                .px(px(3.5))
                                                                .rounded(px(3.0))
                                                                .bg(color_with_alpha(
                                                                    if p.is_dark { 0x000000 } else { 0xffffff },
                                                                    0.28,
                                                                ))
                                                                .font_family(MONO_FONT_FAMILY)
                                                                .text_size(px(8.5))
                                                                .opacity(0.9)
                                                                .child(spk_short.clone()),
                                                        )
                                                    })
                                                    .when(width >= 82.0, |d| {
                                                        d.child(
                                                            div()
                                                                .font_family(MONO_FONT_FAMILY)
                                                                .text_size(px(8.5))
                                                                .opacity(0.68)
                                                                .child(format!("{:.1}s", dur_s)),
                                                        )
                                                    }),
                                            )
                                            .when_some(
                                                preview.filter(|pr| width >= 76.0 && pr.tempo > 1.04),
                                                |d, pr| {
                                                    let badge_col = if pr.tempo > 1.4 {
                                                        p.error
                                                    } else if pr.tempo > 1.18 {
                                                        p.warning
                                                    } else {
                                                        clip_text
                                                    };
                                                    d.child(
                                                        div()
                                                            .px(px(3.5))
                                                            .rounded(px(3.0))
                                                            .bg(color_with_alpha(0x000000, 0.36))
                                                            .font_family(MONO_FONT_FAMILY)
                                                            .text_size(px(8.5))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(badge_col)
                                                            .child(format!("{:.2}x", pr.tempo)),
                                                    )
                                                },
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w_full()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .child(label.clone()),
                                    )
                                })
                                .when(!show_two_row, |d| {
                                    d.child(
                                        div()
                                            .w_full()
                                            .overflow_hidden()
                                            .text_ellipsis()
                                            .whitespace_nowrap()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(9.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child(format!("#{}", idx + 1)),
                                    )
                                })
                                .when_some(fit_bar_color, |d, bar_col| {
                                    d.child(
                                        div()
                                            .absolute()
                                            .left_0()
                                            .right_0()
                                            .bottom_0()
                                            .h(px(2.5))
                                            .bg(bar_col),
                                    )
                                }),
                        )
                        // Right trim handle
                        .child(
                            div()
                                .id(SharedString::from(format!("tl-trim-r-{idx}")))
                                .w(px(7.0))
                                .h_full()
                                .flex_shrink_0()
                                .cursor_col_resize()
                                .flex()
                                .items_center()
                                .justify_center()
                                .hover(|s| s.bg(color_with_alpha(0xffffff, 0.24)))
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
                                )
                                .when(is_active, |d| {
                                    d.child(
                                        div()
                                            .w(px(1.5))
                                            .h(px(12.0))
                                            .rounded(px(1.0))
                                            .bg(handle_grip),
                                    )
                                }),
                        ),
                );
            }
        }

        // --- 3. A2 · SRC Time-Locked Dual-Tone Waveform Canvas ---
        let wf_canvas = canvas(
            |_bounds, _window, _cx| {},
            move |bounds, _, window, _cx| {
                let w = f32::from(bounds.size.width).max(1.0);
                let h = f32::from(bounds.size.height).max(1.0);
                let mid_y = f32::from(bounds.origin.y) + h / 2.0;

                // Subtle active-clip time window projection onto waveform for visual voice alignment
                if let Some((ax0, ax1)) = active_clip_range {
                    let x0 = ax0.max(vis_left);
                    let x1 = ax1.min(vis_right);
                    if x1 > x0 + 1.0 {
                        window.paint_quad(fill(
                            Bounds::new(
                                point(bounds.origin.x + px(x0), bounds.origin.y),
                                size(px(x1 - x0), bounds.size.height),
                            ),
                            color_with_alpha(0x3b82f6, if is_dark { 0.11 } else { 0.08 }),
                        ));
                    }
                }

                // Vertical major grid lines (culled to visible horizontal range)
                let grid_col = color_with_alpha(if is_dark { 0x71717a } else { 0x94a3b8 }, 0.15);
                let mut gt = first_tick;
                while (gt as f64) <= max_ruler_sec {
                    let rx = (gt as f32) * px_per_sec;
                    if rx > vis_right {
                        break;
                    }
                    let gx = bounds.origin.x + px(rx);
                    window.paint_quad(fill(
                        Bounds::new(point(gx, bounds.origin.y), size(px(1.0), bounds.size.height)),
                        grid_col,
                    ));
                    gt += tick_step;
                }

                // 0 dB center axis line
                window.paint_quad(fill(
                    Bounds::new(
                        point(bounds.origin.x + px(vis_left), px(mid_y)),
                        size(px((vis_right - vis_left).max(1.0)), px(1.0)),
                    ),
                    color_with_alpha(if is_dark { 0xa1a1aa } else { 0x64748b }, 0.22),
                ));

                if peaks.is_empty() || wf_dur <= 0.0 {
                    return;
                }

                let bar_step = 2.5_f32;
                let bar_width = 1.6_f32;
                let bar_count = ((w / bar_step).floor() as usize).max(1);
                let start_i = ((vis_left / bar_step).floor() as usize).min(bar_count);
                let end_i = ((vis_right / bar_step).ceil() as usize).min(bar_count);
                let max_h = (h * 0.86).max(6.0);
                let peaks_len = peaks.len() as f64;
                let base_alpha: f32 = if wf_muted { 0.42 } else { 0.84 };
                let core_alpha: f32 = if wf_muted { 0.56 } else { 0.96 };

                for i in start_i..end_i {
                    let bx_local = (i as f32) * bar_step;
                    let t0 = (bx_local as f64) / (px_per_sec as f64);
                    let t1 = ((bx_local + bar_step) as f64) / (px_per_sec as f64);
                    if t0 >= wf_dur {
                        break;
                    }
                    let from = ((t0 / wf_dur) * peaks_len).floor().max(0.0) as usize;
                    let to = (((t1 / wf_dur) * peaks_len).ceil() as usize)
                        .max(from + 1)
                        .min(peaks.len());
                    if from >= peaks.len() {
                        break;
                    }
                    let mut peak = 0.0_f64;
                    let mut sum = 0.0_f64;
                    for &v in &peaks[from..to] {
                        if v > peak {
                            peak = v;
                        }
                        sum += v;
                    }
                    let avg = sum / ((to - from).max(1) as f64);
                    let bh = ((peak.clamp(0.0, 1.0) as f32) * max_h).max(2.0);
                    let core_h = ((avg.clamp(0.0, 1.0) as f32) * max_h * 0.68).max(1.5);
                    let bx = f32::from(bounds.origin.x) + bx_local;
                    let played = bx_local <= playhead_x;

                    let outer_col = if played {
                        Hsla {
                            a: (base_alpha + 0.12).min(1.0),
                            ..primary_color
                        }
                    } else {
                        Hsla {
                            a: base_alpha * 0.68,
                            ..wf_color
                        }
                    };
                    let inner_col = if played {
                        Hsla {
                            l: (primary_color.l + 0.12).min(0.88),
                            a: core_alpha,
                            ..primary_color
                        }
                    } else {
                        Hsla {
                            l: (wf_color.l + 0.08).min(0.82),
                            a: core_alpha * 0.85,
                            ..wf_color
                        }
                    };

                    window.paint_quad(fill(
                        Bounds::new(point(px(bx), px(mid_y - bh / 2.0)), size(px(bar_width), px(bh))),
                        outer_col,
                    ));
                    if bh > 5.0 {
                        window.paint_quad(fill(
                            Bounds::new(
                                point(px(bx), px(mid_y - core_h / 2.0)),
                                size(px(bar_width), px(core_h)),
                            ),
                            inner_col,
                        ));
                    }
                }
            },
        )
        .size_full();

        // --- 4. Main Scrollable Track Stack ---
        let mut track_stack = div()
            .id("timeline-track-canvas")
            .relative()
            .w(px(track_width))
            .min_w_full()
            .h_full()
            .min_h(px(TL_RULER_H + TL_CLIPS_H + TL_WAVEFORM_H))
            .bg(p.bg_root)
            .flex()
            .flex_col()
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                    let b = this.timeline_bounds;
                    let rel_x = f32::from(ev.position.x - b.origin.x).max(0.0) as f64;
                    let t = (rel_x / this.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM) as f64)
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
                    .h(px(TL_WAVEFORM_H))
                    .flex_shrink_0()
                    .bg(p.bg_panel)
                    .border_b_1()
                    .border_color(p.border)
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
                    .top(px(TL_RULER_H))
                    .bottom_0()
                    .w(px(w))
                    .bg(p.cut_fill)
                    .border_x_1()
                    .border_color(p.cut_border)
                    .when(w >= 34.0, |d| {
                        d.child(
                            div()
                                .px(px(4.0))
                                .py(px(1.0))
                                .font_family(MONO_FONT_FAMILY)
                                .text_size(px(8.5))
                                .font_weight(FontWeight::BOLD)
                                .text_color(p.error)
                                .child("CUT"),
                        )
                    }),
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

        // Live floating drag HUD pill during Move / TrimStart / TrimEnd
        let drag_hud: Option<(f32, String)> = match self.timeline_drag {
            Some(TimelineDragKind::Move { idx, .. })
            | Some(TimelineDragKind::TrimStart { idx, .. })
            | Some(TimelineDragKind::TrimEnd { idx, .. }) => self.segments.get(idx).map(|s| {
                let x = ((s.start.max(0.0) as f32) * px_per_sec).max(4.0);
                let text = format!(
                    "{} → {} ({:.2}s)",
                    format_timecode(s.start),
                    format_timecode(s.end),
                    (s.end - s.start).max(0.0)
                );
                (x, text)
            }),
            _ => None,
        };
        if let Some((hx, hud_text)) = drag_hud {
            track_stack = track_stack.child(
                div()
                    .absolute()
                    .left(px(hx))
                    .top(px(2.0))
                    .px(px(6.0))
                    .py(px(2.0))
                    .rounded(px(4.0))
                    .bg(p.primary)
                    .text_color(p.primary_fg)
                    .font_family(MONO_FONT_FAMILY)
                    .text_size(px(9.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .whitespace_nowrap()
                    .child(hud_text),
            );
        }

        // Subtle end-of-media boundary line when timeline track stretches to fill wide viewports
        if track_width > media_width + 4.0 {
            track_stack = track_stack.child(
                div()
                    .absolute()
                    .left(px(media_width))
                    .top(px(TL_RULER_H))
                    .bottom_0()
                    .w(px(1.0))
                    .bg(p.border_bright),
            );
        }

        // Premiere-style Playhead line + cap
        track_stack = track_stack.child(
            div()
                .absolute()
                .left(px(playhead_x))
                .top_0()
                .bottom_0()
                .w(px(1.5))
                .bg(p.playhead)
                .child(
                    div()
                        .absolute()
                        .top(px(1.0))
                        .left(px(-5.0))
                        .w(px(11.0))
                        .h(px(12.0))
                        .rounded_t(px(2.0))
                        .rounded_b(px(5.0))
                        .bg(p.playhead)
                        .border_1()
                        .border_color(color_with_alpha(0xffffff, 0.35)),
                ),
        );

        // --- 5. Fixed Left Track Header Gutter (Premiere Pro style) ---
        let src_badge_text = if self.bg_volume <= 0.001 {
            "MUTED".to_string()
        } else if self.remove_vocals {
            format!("BGM {}%", (self.bg_volume * 100.0).round() as u32)
        } else {
            format!("BG {}%", (self.bg_volume * 100.0).round() as u32)
        };
        let track_headers = div()
            .w(px(TL_HEADER_W))
            .flex_shrink_0()
            .bg(p.bg_elevated)
            .border_r_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            // Ruler corner cell
            .child(
                div()
                    .h(px(TL_RULER_H))
                    .flex_shrink_0()
                    .px(px(8.0))
                    .bg(p.bg_root)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(9.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_dim)
                            .child("TC"),
                    )
                    .child(
                        div()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(9.0))
                            .text_color(p.text_muted)
                            .child(format!("{}px/s", px_per_sec.round() as u32)),
                    ),
            )
            // A1 · DUB Track Header
            .child(
                div()
                    .relative()
                    .h(px(TL_CLIPS_H))
                    .flex_shrink_0()
                    .pl(px(9.0))
                    .pr(px(6.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .justify_center()
                    .gap(px(2.0))
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .top_0()
                            .bottom_0()
                            .w(px(3.0))
                            .bg(p.primary),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .px(px(4.0))
                                    .py(px(1.0))
                                    .rounded(px(3.0))
                                    .bg(p.primary_bg)
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(9.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(p.primary)
                                    .child("A1"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_main)
                                    .child("DUB"),
                            ),
                    )
                    .child(
                        div()
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(9.5))
                            .text_color(p.text_dim)
                            .child(if self.segments.is_empty() {
                                "No clips".to_string()
                            } else {
                                format!("{} lines", self.segments.len())
                            }),
                    ),
            )
            // A2 · SRC Track Header (clickable mute/mix toggle!)
            .child(
                div()
                    .relative()
                    .h(px(TL_WAVEFORM_H))
                    .flex_shrink_0()
                    .pl(px(9.0))
                    .pr(px(6.0))
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .justify_center()
                    .gap(px(2.0))
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .top_0()
                            .bottom_0()
                            .w(px(3.0))
                            .bg(if wf_muted { p.border_bright } else { p.cyan }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .px(px(4.0))
                                    .py(px(1.0))
                                    .rounded(px(3.0))
                                    .bg(color_with_alpha(
                                        if wf_muted { 0x71717a } else { 0x06b6d4 },
                                        0.16,
                                    ))
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(9.0))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(if wf_muted { p.text_dim } else { p.cyan })
                                    .child("A2"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_main)
                                    .child("SRC"),
                            ),
                    )
                    .child(
                        div()
                            .id("tl-src-mix-toggle")
                            .cursor_pointer()
                            .px(px(4.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .hover(|s| s.border_color(p.border_bright))
                            .font_family(MONO_FONT_FAMILY)
                            .text_size(px(8.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(if wf_muted { p.text_dim } else { p.cyan })
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !this.running {
                                    if this.bg_volume <= 0.001 {
                                        this.bg_volume = 0.15;
                                        this.duck = true;
                                    } else {
                                        this.bg_volume = 0.0;
                                    }
                                    cx.notify();
                                }
                            }))
                            .child(src_badge_text),
                    ),
            );

        // --- 6. Full-Length Timeline Overview Minimap ---
        let minimap_clips: Vec<(f32, f32, u32)> = self
            .segments
            .iter()
            .map(|seg| {
                let pal = get_speaker_palette(&seg.speaker, &speakers);
                (
                    (seg.start.max(0.0) / total_dur) as f32,
                    (seg.end.max(seg.start) / total_dur) as f32,
                    pal.border,
                )
            })
            .collect();
        let minimap_cuts: Vec<(f32, f32)> = self
            .cut_ranges
            .iter()
            .map(|r| ((r.start / total_dur) as f32, (r.end / total_dur) as f32))
            .collect();
        let vp_frac_start = (scroll_x / track_width).clamp(0.0, 1.0);
        let vp_frac_end = ((scroll_x + viewport_w) / track_width).clamp(vp_frac_start, 1.0);
        let playhead_frac = ((self.current_time / total_dur) as f32).clamp(0.0, 1.0);

        let minimap_canvas = canvas(
            {
                let entity = cx.entity().downgrade();
                move |bounds, _window, cx| {
                    if let Some(app) = entity.upgrade() {
                        app.update(cx, |this, _| {
                            this.timeline_minimap_bounds = bounds;
                        });
                    }
                }
            },
            move |bounds, _, window, _cx| {
                let w = f32::from(bounds.size.width).max(1.0);
                let h = f32::from(bounds.size.height).max(1.0);

                // Clip density ticks
                for &(s_frac, e_frac, hex) in &minimap_clips {
                    let x0 = s_frac * w;
                    let cw = ((e_frac - s_frac) * w).max(1.5);
                    window.paint_quad(fill(
                        Bounds::new(
                            point(bounds.origin.x + px(x0), bounds.origin.y + px(5.0)),
                            size(px(cw), px((h - 10.0).max(4.0))),
                        ),
                        color_with_alpha(hex, 0.78),
                    ));
                }

                // Cut range indicators
                for &(s_frac, e_frac) in &minimap_cuts {
                    let x0 = s_frac * w;
                    let cw = ((e_frac - s_frac) * w).max(2.0);
                    window.paint_quad(fill(
                        Bounds::new(
                            point(bounds.origin.x + px(x0), bounds.origin.y),
                            size(px(cw), bounds.size.height),
                        ),
                        cut_fill,
                    ));
                }

                // Visible viewport window bracket
                let vx0 = vp_frac_start * w;
                let vw = ((vp_frac_end - vp_frac_start) * w).max(14.0).min(w - vx0);
                window.paint_quad(fill(
                    Bounds::new(
                        point(bounds.origin.x + px(vx0), bounds.origin.y + px(1.0)),
                        size(px(vw), px((h - 2.0).max(4.0))),
                    ),
                    color_with_alpha(if is_dark { 0xffffff } else { 0x0f172a }, 0.12),
                ));
                // Left/right viewport edge ticks
                let edge_col = color_with_alpha(if is_dark { 0xe4e4e7 } else { 0x334155 }, 0.55);
                window.paint_quad(fill(
                    Bounds::new(
                        point(bounds.origin.x + px(vx0), bounds.origin.y + px(1.0)),
                        size(px(1.5), px((h - 2.0).max(4.0))),
                    ),
                    edge_col,
                ));
                window.paint_quad(fill(
                    Bounds::new(
                        point(bounds.origin.x + px((vx0 + vw - 1.5).max(vx0)), bounds.origin.y + px(1.0)),
                        size(px(1.5), px((h - 2.0).max(4.0))),
                    ),
                    edge_col,
                ));

                // Playhead needle
                let px_x = playhead_frac * w;
                window.paint_quad(fill(
                    Bounds::new(
                        point(bounds.origin.x + px(px_x), bounds.origin.y),
                        size(px(2.0), bounds.size.height),
                    ),
                    playhead_color,
                ));
            },
        )
        .size_full();

        div()
            .size_full()
            .bg(p.bg_panel)
            .border_1()
            .border_color(p.border)
            .rounded(px(StudioTokens::RADIUS_LG))
            .overflow_hidden()
            .flex()
            .flex_col()
            // Timeline toolbar (Adobe 34px panel header)
            .child(
                div()
                    .h(px(StudioTokens::BAR_H))
                    .px(px(10.0))
                    .flex_shrink_0()
                    .bg(p.bg_elevated)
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
                            // Premiere-style blue timecode + total duration (hard-locked width prevents playback jitter)
                            .child(
                                div()
                                    .w(px(148.0))
                                    .min_w(px(148.0))
                                    .max_w(px(148.0))
                                    .flex_shrink_0()
                                    .overflow_hidden()
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(4.0))
                                    .bg(p.bg_root)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .items_center()
                                    .justify_center()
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
                                            .w(px(70.0))
                                            .min_w(px(70.0))
                                            .max_w(px(70.0))
                                            .flex_shrink_0()
                                            .overflow_hidden()
                                            .font_family(MONO_FONT_FAMILY)
                                            .text_size(px(10.0))
                                            .text_color(p.text_dim)
                                            .whitespace_nowrap()
                                            .child(format!("/ {}", format_timecode_padded(total_dur))),
                                    ),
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
                                    this.zoom_timeline(this.px_per_sec * 0.78, None, cx);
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
                                    this.zoom_timeline(this.px_per_sec * 1.28, None, cx);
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
                                .px(px(6.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let dur = this.total_timeline_duration().max(1.0) as f32;
                                    let avail =
                                        f32::from(this.timeline_viewport_bounds.size.width)
                                            .max(480.0)
                                            - 16.0;
                                    this.px_per_sec = (avail / dur).clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
                                    this.timeline_scroll_handle
                                        .set_offset(point(px(0.0), px(0.0)));
                                    cx.notify();
                                })),
                                "Fit entire timeline duration to viewport",
                            ))
                            .child(toolbar_sep(p))
                            .child(with_tooltip(
                                studio_btn_icon(
                                    "tl-snap-toggle",
                                    IconName::Crosshair,
                                    "Snap",
                                    if self.timeline_snap {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Subtle
                                    },
                                    false,
                                    p,
                                )
                                .h(px(22.0))
                                .px(px(6.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.timeline_snap = !this.timeline_snap;
                                    cx.notify();
                                })),
                                "Magnetic clip snapping (hold Alt while dragging to bypass)",
                            ))
                            .child(with_tooltip(
                                studio_btn(
                                    "tl-follow-toggle",
                                    "Follow",
                                    if self.timeline_follow {
                                        PillVariant::PrimaryGhost
                                    } else {
                                        PillVariant::Subtle
                                    },
                                    false,
                                    p,
                                )
                                .h(px(22.0))
                                .px(px(6.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.timeline_follow = !this.timeline_follow;
                                    cx.notify();
                                })),
                                "Auto-scroll timeline to follow playhead during playback",
                            ))
                            .when_some(self.active_index, |d, active_idx| {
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
                                        .px(px(6.0))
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
                                        .px(px(6.0))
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
                                        .px(px(6.0))
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            if let Some(idx) = this.active_index {
                                                this.split_segment(idx, window, cx);
                                            }
                                        })),
                                        "Split active clip at playhead or midpoint",
                                    ))
                                    .child(with_tooltip(
                                        studio_icon_btn_svg(
                                            "tl-preview-active",
                                            IconName::Play,
                                            PillVariant::Subtle,
                                            self.running,
                                            p,
                                        )
                                        .h(px(22.0))
                                        .min_w(px(22.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.preview_segment(active_idx, cx);
                                        })),
                                        "Preview Khmer voice for active clip (or double-click clip)",
                                    ))
                            }),
                    )
                    .when(has_segments, |d| {
                        let has_khmer = self
                            .segments
                            .iter()
                            .any(|s| !s.km_text.trim().is_empty());
                        let tl_busy = self.running || self.retranslating;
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
                                        tl_busy || !has_khmer,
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
                                        tl_busy
                                            || !has_video
                                            || !has_khmer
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
                                        PillVariant::Default,
                                        tl_busy || !has_video || !has_khmer,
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
            // Main track body: Fixed left headers + Horizontally scrollable lanes
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .overflow_hidden()
                    .child(track_headers)
                    .child(
                        div()
                            .relative()
                            .flex_1()
                            .min_w_0()
                            .min_h_0()
                            .h_full()
                            .flex()
                            .flex_col()
                            .overflow_hidden()
                            .child(
                                canvas(
                                    {
                                        let entity = cx.entity().downgrade();
                                        move |bounds, _window, cx| {
                                            if let Some(app) = entity.upgrade() {
                                                app.update(cx, |this, cx| {
                                                    let prev_w = f32::from(
                                                        this.timeline_viewport_bounds.size.width,
                                                    );
                                                    let next_w = f32::from(bounds.size.width);
                                                    this.timeline_viewport_bounds = bounds;
                                                    if (next_w - prev_w).abs() > 1.0 {
                                                        cx.notify();
                                                    }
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
                                    .flex_1()
                                    .w_full()
                                    .h_full()
                                    .min_w_0()
                                    .min_h_0()
                                    .overflow_x_scroll()
                                    .track_scroll(&self.timeline_scroll_handle)
                                    .on_scroll(cx.listener(|this, ev: &ScrollEvent, _, cx| {
                                        let (dx, dy) = match ev.delta {
                                            ScrollDelta::Pixels(pt) => {
                                                (f32::from(pt.x), f32::from(pt.y))
                                            }
                                            ScrollDelta::Lines(pt) => (pt.x * 36.0, pt.y * 36.0),
                                        };
                                        if ev.modifiers.control
                                            || ev.modifiers.alt
                                            || ev.modifiers.platform
                                        {
                                            if dy.abs() > 0.1 {
                                                let factor = if dy > 0.0 { 1.16 } else { 0.86 };
                                                this.zoom_timeline(
                                                    this.px_per_sec * factor,
                                                    Some(f32::from(ev.position.x)),
                                                    cx,
                                                );
                                            }
                                        } else if dx.abs() < 0.1 && dy.abs() > 0.1 {
                                            // Map plain vertical scroll wheel to smooth horizontal timeline pan
                                            let zoom =
                                                this.px_per_sec.clamp(TL_MIN_ZOOM, TL_MAX_ZOOM);
                                            let vp_w = f32::from(
                                                this.timeline_viewport_bounds.size.width,
                                            )
                                            .max(200.0);
                                            let max_scroll = ((this.total_timeline_duration()
                                                as f32)
                                                * zoom
                                                - vp_w)
                                                .max(0.0);
                                            let cur = (-f32::from(
                                                this.timeline_scroll_handle.offset().x,
                                            ))
                                            .max(0.0);
                                            let next = (cur - dy).clamp(0.0, max_scroll);
                                            this.timeline_scroll_handle
                                                .set_offset(point(px(-next), px(0.0)));
                                            cx.notify();
                                        }
                                    }))
                                    .child(track_stack),
                            ),
                    ),
            )
            // Bottom Full-Length Timeline Overview Minimap Bar
            .child(
                div()
                    .h(px(TL_MINIMAP_H))
                    .flex_shrink_0()
                    .bg(p.bg_root)
                    .border_t_1()
                    .border_color(p.border)
                    .flex()
                    .items_stretch()
                    .child(
                        div()
                            .w(px(TL_HEADER_W))
                            .flex_shrink_0()
                            .px(px(8.0))
                            .border_r_1()
                            .border_color(p.border)
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(8.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_dim)
                                    .child("MAP"),
                            )
                            .child(
                                div()
                                    .font_family(MONO_FONT_FAMILY)
                                    .text_size(px(8.5))
                                    .text_color(p.text_muted)
                                    .child(format_ruler_time(total_dur)),
                            ),
                    )
                    .child(
                        div()
                            .id("timeline-minimap")
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                    let b = this.timeline_minimap_bounds;
                                    let w = f32::from(b.size.width).max(1.0);
                                    let rel = ((f32::from(ev.position.x - b.origin.x)) / w)
                                        .clamp(0.0, 1.0)
                                        as f64;
                                    let t = ((rel * this.total_timeline_duration()) * 100.0)
                                        .round()
                                        / 100.0;
                                    this.seek_video(t, cx);
                                    this.center_timeline_on_time(t);
                                    this.timeline_drag = Some(TimelineDragKind::MinimapScrub);
                                }),
                            )
                            .child(minimap_canvas),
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
