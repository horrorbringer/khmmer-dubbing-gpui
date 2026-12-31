use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use gpui_kit::RenderImage;
use image::{Frame, RgbaImage};
use smallvec::smallvec;

use crate::models::{blur_region_corners_px, BlurMode, BlurRegion, BlurShape};

/// Compute a lightweight fingerprint for the active blur state on `frame_gen` at `current_time`.
/// Returns `None` when no mask is enabled and active at `current_time` (fast zero-copy path).
pub fn compute_blur_fingerprint(
    frame_gen: u64,
    regions: &[BlurRegion],
    current_time: f64,
) -> Option<u64> {
    let mut hasher = DefaultHasher::new();
    let mut active_count = 0usize;
    frame_gen.hash(&mut hasher);
    for (idx, r) in regions.iter().enumerate() {
        if !r.is_active_at(current_time) {
            continue;
        }
        active_count += 1;
        idx.hash(&mut hasher);
        (r.x.to_bits()).hash(&mut hasher);
        (r.y.to_bits()).hash(&mut hasher);
        (r.w.to_bits()).hash(&mut hasher);
        (r.h.to_bits()).hash(&mut hasher);
        (r.angle.to_bits()).hash(&mut hasher);
        (r.mode as u8).hash(&mut hasher);
        (r.shape as u8).hash(&mut hasher);
        r.strength.hash(&mut hasher);
        (r.opacity.to_bits()).hash(&mut hasher);
        r.feather.hash(&mut hasher);
        r.invert.hash(&mut hasher);
        r.color.0.hash(&mut hasher);
    }
    if active_count == 0 {
        None
    } else {
        Some(hasher.finish())
    }
}

/// Apply all active blur/mosaic/box/solid masks directly onto a BGRA video frame and
/// wrap the result into a GPUI `RenderImage`.
pub fn render_blurred_frame(
    src_bgra: &[u8],
    width: u32,
    height: u32,
    regions: &[BlurRegion],
    current_time: f64,
) -> Option<Arc<RenderImage>> {
    let pixels = apply_blur_regions_bgra(src_bgra, width, height, regions, current_time)?;
    let img = RgbaImage::from_raw(width, height, pixels)?;
    Some(Arc::new(RenderImage::new(smallvec![Frame::new(img)])))
}

/// Pure pixel-level BGRA compositor applying all active `BlurRegion` masks sequentially.
pub fn apply_blur_regions_bgra(
    src_bgra: &[u8],
    width: u32,
    height: u32,
    regions: &[BlurRegion],
    current_time: f64,
) -> Option<Vec<u8>> {
    let w = width as usize;
    let h = height as usize;
    let expected = w.checked_mul(h)?.checked_mul(4)?;
    if w == 0 || h == 0 || src_bgra.len() < expected {
        return None;
    }
    let mut dst = src_bgra[..expected].to_vec();
    let mut any_applied = false;
    for r in regions {
        if !r.is_active_at(current_time) {
            continue;
        }
        apply_single_region_bgra(&mut dst, w, h, r);
        any_applied = true;
    }
    if any_applied {
        Some(dst)
    } else {
        None
    }
}

#[inline]
fn shape_sdf(lx: f32, ly: f32, hw: f32, hh: f32, shape: BlurShape) -> f32 {
    match shape {
        BlurShape::Rect => {
            let dx = lx.abs() - hw;
            let dy = ly.abs() - hh;
            dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0)
        }
        BlurShape::Rounded => {
            let rad = hw.min(hh) * 0.44;
            let dx = lx.abs() - (hw - rad);
            let dy = ly.abs() - (hh - rad);
            dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - rad
        }
        BlurShape::Ellipse => {
            let nx = lx / hw;
            let ny = ly / hh;
            let k0 = nx.hypot(ny);
            if k0 < 1e-6 {
                return -hw.min(hh);
            }
            let k1 = (lx / (hw * hw)).hypot(ly / (hh * hh)).max(1e-6);
            k0 * (k0 - 1.0) / k1
        }
    }
}

#[inline]
fn coverage_from_sdf(sdf: f32, feather_px: f32, invert: bool, opacity: f32) -> f32 {
    let mut cov = if feather_px <= 0.5 {
        (0.5 - sdf).clamp(0.0, 1.0)
    } else {
        let t = ((feather_px - sdf) / (2.0 * feather_px)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    if invert {
        cov = 1.0 - cov;
    }
    cov * opacity
}

fn apply_single_region_bgra(dst: &mut [u8], w: usize, h: usize, r: &BlurRegion) {
    let wf = w as f32;
    let hf = h as f32;
    let (cx_n, cy_n) = r.center();
    let cx = (cx_n as f32) * wf;
    let cy = (cy_n as f32) * hf;
    let hw = ((r.w as f32) * wf * 0.5).max(1.0);
    let hh = ((r.h as f32) * hf * 0.5).max(1.0);
    let (ux, uy) = r.rotated_axes();
    let feather_px = (r.feather as f32).clamp(0.0, 40.0);
    let opacity = (r.opacity as f32).clamp(0.05, 1.0);

    // Axis-aligned affected ROI in frame pixels
    let (rx0, ry0, rx1, ry1) = if r.invert {
        (0usize, 0usize, w, h)
    } else {
        let corners = blur_region_corners_px(r, 0.0, 0.0, wf, hf);
        let pad = feather_px.ceil() + 2.0;
        let min_x = corners.iter().map(|c| c.0).fold(f32::INFINITY, f32::min) - pad;
        let max_x = corners.iter().map(|c| c.0).fold(f32::NEG_INFINITY, f32::max) + pad;
        let min_y = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min) - pad;
        let max_y = corners.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max) + pad;
        let x0 = (min_x.floor().max(0.0) as usize).min(w);
        let y0 = (min_y.floor().max(0.0) as usize).min(h);
        let x1 = (max_x.ceil().max(0.0) as usize).min(w);
        let y1 = (max_y.ceil().max(0.0) as usize).min(h);
        (x0, y0, x1, y1)
    };

    if rx1 <= rx0 || ry1 <= ry0 {
        return;
    }

    match r.mode {
        BlurMode::Solid => {
            // GPUI RenderImage pixel order is BGRA
            let sb = (r.color.0 & 0xff) as f32;
            let sg = ((r.color.0 >> 8) & 0xff) as f32;
            let sr = ((r.color.0 >> 16) & 0xff) as f32;
            for py in ry0..ry1 {
                let dy = (py as f32 + 0.5) - cy;
                let row_off = py * w * 4;
                for px in rx0..rx1 {
                    let dx = (px as f32 + 0.5) - cx;
                    let lx = dx * ux.0 + dy * ux.1;
                    let ly = dx * uy.0 + dy * uy.1;
                    let sdf = shape_sdf(lx, ly, hw, hh, r.shape);
                    let alpha = coverage_from_sdf(sdf, feather_px, r.invert, opacity);
                    if alpha <= 0.002 {
                        continue;
                    }
                    let off = row_off + px * 4;
                    let inv = 1.0 - alpha;
                    dst[off] = (dst[off] as f32 * inv + sb * alpha).round() as u8;
                    dst[off + 1] = (dst[off + 1] as f32 * inv + sg * alpha).round() as u8;
                    dst[off + 2] = (dst[off + 2] as f32 * inv + sr * alpha).round() as u8;
                    dst[off + 3] = 255;
                }
            }
        }
        BlurMode::Mosaic => {
            let blk = (r.strength as usize).clamp(4, 64);
            let tx0 = rx0 / blk;
            let tx1 = (rx1 + blk - 1) / blk;
            let ty0 = ry0 / blk;
            let ty1 = (ry1 + blk - 1) / blk;
            for ty in ty0..ty1 {
                let by0 = ty * blk;
                let by1 = (by0 + blk).min(h);
                for tx in tx0..tx1 {
                    let bx0 = tx * blk;
                    let bx1 = (bx0 + blk).min(w);
                    // Average tile color directly from dst
                    let mut sum_b = 0u64;
                    let mut sum_g = 0u64;
                    let mut sum_r = 0u64;
                    let mut count = 0u64;
                    for py in by0..by1 {
                        let row_off = py * w * 4;
                        for px in bx0..bx1 {
                            let off = row_off + px * 4;
                            sum_b += dst[off] as u64;
                            sum_g += dst[off + 1] as u64;
                            sum_r += dst[off + 2] as u64;
                            count += 1;
                        }
                    }
                    if count == 0 {
                        continue;
                    }
                    let avg_b = (sum_b / count) as f32;
                    let avg_g = (sum_g / count) as f32;
                    let avg_r = (sum_r / count) as f32;

                    let py_start = by0.max(ry0);
                    let py_end = by1.min(ry1);
                    let px_start = bx0.max(rx0);
                    let px_end = bx1.min(rx1);
                    for py in py_start..py_end {
                        let dy = (py as f32 + 0.5) - cy;
                        let row_off = py * w * 4;
                        for px in px_start..px_end {
                            let dx = (px as f32 + 0.5) - cx;
                            let lx = dx * ux.0 + dy * ux.1;
                            let ly = dx * uy.0 + dy * uy.1;
                            let sdf = shape_sdf(lx, ly, hw, hh, r.shape);
                            let alpha = coverage_from_sdf(sdf, feather_px, r.invert, opacity);
                            if alpha <= 0.002 {
                                continue;
                            }
                            let off = row_off + px * 4;
                            let inv = 1.0 - alpha;
                            dst[off] = (dst[off] as f32 * inv + avg_b * alpha).round() as u8;
                            dst[off + 1] =
                                (dst[off + 1] as f32 * inv + avg_g * alpha).round() as u8;
                            dst[off + 2] =
                                (dst[off + 2] as f32 * inv + avg_r * alpha).round() as u8;
                            dst[off + 3] = 255;
                        }
                    }
                }
            }
        }
        BlurMode::Blur | BlurMode::Box => {
            // Scale radius cleanly to match FFmpeg gblur/boxblur feel
            let raw_radius = match r.mode {
                BlurMode::Box => (r.strength as f32).clamp(2.0, 36.0),
                _ => (r.strength as f32 * 0.9).clamp(2.0, 34.0),
            };
            let roi_w = rx1 - rx0;
            let roi_h = ry1 - ry0;
            let roi_pixels = roi_w * roi_h;

            // Adaptive downsample keeps 1080p/4K full-frame blurs silky smooth at 60 FPS
            let ds: usize = if roi_pixels > 900_000 {
                4
            } else if roi_pixels > 220_000 || raw_radius > 10.0 {
                2
            } else {
                1
            };

            let pad = (raw_radius.ceil() as usize + ds * 2).min(64);
            let sx0 = rx0.saturating_sub(pad);
            let sy0 = ry0.saturating_sub(pad);
            let sx1 = (rx1 + pad).min(w);
            let sy1 = (ry1 + pad).min(h);
            let sw = sx1 - sx0;
            let sh = sy1 - sy0;
            if sw < 2 || sh < 2 {
                return;
            }

            let bw = (sw + ds - 1) / ds;
            let bh = (sh + ds - 1) / ds;
            let mut buf = vec![0u8; bw * bh * 4];
            if ds == 1 {
                for y in 0..bh {
                    let src_start = ((sy0 + y) * w + sx0) * 4;
                    let dst_start = y * bw * 4;
                    buf[dst_start..dst_start + bw * 4]
                        .copy_from_slice(&dst[src_start..src_start + bw * 4]);
                }
            } else {
                for y in 0..bh {
                    let py0 = sy0 + y * ds;
                    let py1 = (py0 + ds).min(sy1);
                    for x in 0..bw {
                        let px0 = sx0 + x * ds;
                        let px1 = (px0 + ds).min(sx1);
                        let mut sb = 0u32;
                        let mut sg = 0u32;
                        let mut sr = 0u32;
                        let mut cnt = 0u32;
                        for py in py0..py1 {
                            let row = py * w * 4;
                            for px in px0..px1 {
                                let o = row + px * 4;
                                sb += dst[o] as u32;
                                sg += dst[o + 1] as u32;
                                sr += dst[o + 2] as u32;
                                cnt += 1;
                            }
                        }
                        let o = (y * bw + x) * 4;
                        buf[o] = (sb / cnt) as u8;
                        buf[o + 1] = (sg / cnt) as u8;
                        buf[o + 2] = (sr / cnt) as u8;
                        buf[o + 3] = 255;
                    }
                }
            }

            let rad_ds = ((raw_radius / ds as f32).round() as usize).clamp(1, 32);
            let passes = if r.mode == BlurMode::Blur { 3 } else { 2 };
            let mut scratch = vec![0u8; bw * bh * 4];
            for _ in 0..passes {
                box_blur_h(&buf, &mut scratch, bw, bh, rad_ds);
                box_blur_v(&scratch, &mut buf, bw, bh, rad_ds);
            }

            // Bilinear-sample blurred buffer back into dst inside ROI
            let inv_ds = 1.0 / (ds as f32);
            let max_fx = (bw.saturating_sub(1)) as f32;
            let max_fy = (bh.saturating_sub(1)) as f32;

            for py in ry0..ry1 {
                let dy = (py as f32 + 0.5) - cy;
                let fy = (((py - sy0) as f32 + 0.5) * inv_ds - 0.5).clamp(0.0, max_fy);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(bh - 1);
                let wy = fy - y0 as f32;
                let row_off = py * w * 4;
                let b_row0 = y0 * bw * 4;
                let b_row1 = y1 * bw * 4;

                for px in rx0..rx1 {
                    let dx = (px as f32 + 0.5) - cx;
                    let lx = dx * ux.0 + dy * ux.1;
                    let ly = dx * uy.0 + dy * uy.1;
                    let sdf = shape_sdf(lx, ly, hw, hh, r.shape);
                    let alpha = coverage_from_sdf(sdf, feather_px, r.invert, opacity);
                    if alpha <= 0.002 {
                        continue;
                    }

                    let fx = (((px - sx0) as f32 + 0.5) * inv_ds - 0.5).clamp(0.0, max_fx);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(bw - 1);
                    let wx = fx - x0 as f32;

                    let o00 = b_row0 + x0 * 4;
                    let o10 = b_row0 + x1 * 4;
                    let o01 = b_row1 + x0 * 4;
                    let o11 = b_row1 + x1 * 4;

                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;

                    let bb = buf[o00] as f32 * w00
                        + buf[o10] as f32 * w10
                        + buf[o01] as f32 * w01
                        + buf[o11] as f32 * w11;
                    let bg = buf[o00 + 1] as f32 * w00
                        + buf[o10 + 1] as f32 * w10
                        + buf[o01 + 1] as f32 * w01
                        + buf[o11 + 1] as f32 * w11;
                    let br = buf[o00 + 2] as f32 * w00
                        + buf[o10 + 2] as f32 * w10
                        + buf[o01 + 2] as f32 * w01
                        + buf[o11 + 2] as f32 * w11;

                    let off = row_off + px * 4;
                    let inv = 1.0 - alpha;
                    dst[off] = (dst[off] as f32 * inv + bb * alpha).round() as u8;
                    dst[off + 1] = (dst[off + 1] as f32 * inv + bg * alpha).round() as u8;
                    dst[off + 2] = (dst[off + 2] as f32 * inv + br * alpha).round() as u8;
                    dst[off + 3] = 255;
                }
            }
        }
    }
}

/// O(1)-per-pixel sliding-window horizontal box blur on packed BGRA buffer.
fn box_blur_h(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let rad = radius.min(w.saturating_sub(1).max(1));
    let win = (rad * 2 + 1) as u32;
    let last_x = w - 1;
    for y in 0..h {
        let row = y * w * 4;
        let first = row;
        let mut sb = src[first] as u32 * (rad as u32 + 1);
        let mut sg = src[first + 1] as u32 * (rad as u32 + 1);
        let mut sr = src[first + 2] as u32 * (rad as u32 + 1);
        for i in 1..=rad {
            let idx = row + i.min(last_x) * 4;
            sb += src[idx] as u32;
            sg += src[idx + 1] as u32;
            sr += src[idx + 2] as u32;
        }
        for x in 0..w {
            let out = row + x * 4;
            dst[out] = (sb / win) as u8;
            dst[out + 1] = (sg / win) as u8;
            dst[out + 2] = (sr / win) as u8;
            dst[out + 3] = 255;

            let rem_x = x.saturating_sub(rad);
            let add_x = (x + rad + 1).min(last_x);
            let rem = row + rem_x * 4;
            let add = row + add_x * 4;
            sb = sb + src[add] as u32 - src[rem] as u32;
            sg = sg + src[add + 1] as u32 - src[rem + 1] as u32;
            sr = sr + src[add + 2] as u32 - src[rem + 2] as u32;
        }
    }
}

/// O(1)-per-pixel sliding-window vertical box blur on packed BGRA buffer.
fn box_blur_v(src: &[u8], dst: &mut [u8], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let rad = radius.min(h.saturating_sub(1).max(1));
    let win = (rad * 2 + 1) as u32;
    let last_y = h - 1;
    let stride = w * 4;
    for x in 0..w {
        let col = x * 4;
        let mut sb = src[col] as u32 * (rad as u32 + 1);
        let mut sg = src[col + 1] as u32 * (rad as u32 + 1);
        let mut sr = src[col + 2] as u32 * (rad as u32 + 1);
        for i in 1..=rad {
            let idx = i.min(last_y) * stride + col;
            sb += src[idx] as u32;
            sg += src[idx + 1] as u32;
            sr += src[idx + 2] as u32;
        }
        for y in 0..h {
            let out = y * stride + col;
            dst[out] = (sb / win) as u8;
            dst[out + 1] = (sg / win) as u8;
            dst[out + 2] = (sr / win) as u8;
            dst[out + 3] = 255;

            let rem_y = y.saturating_sub(rad);
            let add_y = (y + rad + 1).min(last_y);
            let rem = rem_y * stride + col;
            let add = add_y * stride + col;
            sb = sb + src[add] as u32 - src[rem] as u32;
            sg = sg + src[add + 1] as u32 - src[rem + 1] as u32;
            sr = sr + src[add + 2] as u32 - src[rem + 2] as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::BlurColor;

    #[test]
    fn solid_mode_blends_bgra_with_opacity() {
        let w = 40u32;
        let h = 40u32;
        let mut src = vec![0u8; (w * h * 4) as usize];
        for px in src.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let region = BlurRegion {
            mode: BlurMode::Solid,
            color: BlurColor(0xff0000), // pure red -> BGRA (0, 0, 255, 255)
            opacity: 0.5,
            ..BlurRegion::from_rect(0.25, 0.25, 0.5, 0.5)
        };
        let out = apply_blur_regions_bgra(&src, w, h, &[region], 0.0).expect("should composite");
        // Center pixel (20, 20) should be ~50% red in BGRA
        let center = ((20 * w + 20) * 4) as usize;
        assert_eq!(out[center], 0);
        assert_eq!(out[center + 1], 0);
        assert!((out[center + 2] as i32 - 128).abs() <= 2);
        // Corner pixel (0, 0) outside mask must stay black
        assert_eq!(out[2], 0);
    }

    #[test]
    fn gaussian_blur_smooths_sharp_edge_and_respects_invert() {
        let w = 64u32;
        let h = 64u32;
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let v = if x < w / 2 { 0u8 } else { 255u8 };
                src[off] = v;
                src[off + 1] = v;
                src[off + 2] = v;
                src[off + 3] = 255;
            }
        }
        // Normal blur across the center edge (x=32) should soften pixel x=31 from 0 toward gray
        let blur_r = BlurRegion {
            mode: BlurMode::Blur,
            strength: 12,
            opacity: 1.0,
            ..BlurRegion::from_rect(0.2, 0.2, 0.6, 0.6)
        };
        let out = apply_blur_regions_bgra(&src, w, h, &[blur_r], 0.0).expect("blur output");
        let edge_left = ((32 * w + 31) * 4) as usize;
        assert!(out[edge_left] > 40 && out[edge_left] < 220, "got {}", out[edge_left]);
        // Outside mask at (0, 0) stays 0
        assert_eq!(out[0], 0);

        // Inverted blur keeps center sharp (x=31 stays 0) while softening outside edge at y=2, x=31
        let inv_r = BlurRegion {
            invert: true,
            ..blur_r
        };
        let inv_out = apply_blur_regions_bgra(&src, w, h, &[inv_r], 0.0).expect("invert output");
        assert_eq!(inv_out[edge_left], 0);
        let top_edge = ((2 * w + 31) * 4) as usize;
        assert!(inv_out[top_edge] > 40 && inv_out[top_edge] < 220);
    }

    #[test]
    fn fingerprint_none_when_inactive_or_outside_time_window() {
        let timed = BlurRegion {
            start_time: Some(5.0),
            end_time: Some(10.0),
            ..BlurRegion::centered_default()
        };
        assert_eq!(compute_blur_fingerprint(1, &[timed], 2.0), None);
        assert!(compute_blur_fingerprint(1, &[timed], 7.0).is_some());
    }
}
