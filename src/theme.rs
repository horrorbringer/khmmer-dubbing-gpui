use gpui_kit::{App, Hsla, Window, hsla, rgb, rgba};
use gpui_kit::component::{Theme, ThemeMode as KitThemeMode};

use crate::models::ThemeMode;

pub const KHMER_FONT_FAMILY: &str = "Kantumruy Pro";
#[cfg(target_os = "linux")]
pub const MONO_FONT_FAMILY: &str = "Noto Sans Mono";
#[cfg(not(target_os = "linux"))]
pub const MONO_FONT_FAMILY: &str = "monospace";

/// Shared layout & sizing scale for all studio surfaces and controls.
#[allow(dead_code)]
pub struct StudioTokens;

#[allow(dead_code)]
impl StudioTokens {
    pub const HEADER_H: f32 = 44.0;
    pub const BAR_H: f32 = 34.0;
    pub const CONTROL_H_SM: f32 = 22.0;
    pub const CONTROL_H_MD: f32 = 25.0;
    pub const RADIUS_SM: f32 = 4.0;
    pub const RADIUS_MD: f32 = 5.0;
    pub const RADIUS_LG: f32 = 5.0;
    pub const WORKSPACE_PAD: f32 = 5.0;
    pub const ICON_XS: f32 = 11.5;
    pub const ICON_SM: f32 = 13.0;
    pub const ICON_MD: f32 = 15.0;
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct StudioPalette {
    pub is_dark: bool,
    pub bg_root: Hsla,
    pub bg_panel: Hsla,
    pub bg_elevated: Hsla,
    pub bg_hover: Hsla,
    pub bg_segmented: Hsla,
    pub bg_stage: Hsla,
    pub border: Hsla,
    pub border_bright: Hsla,
    pub text_main: Hsla,
    pub text_muted: Hsla,
    pub text_dim: Hsla,
    pub primary: Hsla,
    pub primary_hover: Hsla,
    pub primary_bg: Hsla,
    pub primary_border: Hsla,
    pub primary_fg: Hsla,
    pub success: Hsla,
    pub success_bg: Hsla,
    pub success_border: Hsla,
    pub warning: Hsla,
    pub warning_bg: Hsla,
    pub warning_border: Hsla,
    pub error: Hsla,
    pub error_bg: Hsla,
    pub error_border: Hsla,
    pub info: Hsla,
    pub info_bg: Hsla,
    pub info_border: Hsla,
    pub cyan: Hsla,
    pub cyan_bg: Hsla,
    pub purple: Hsla,
    pub purple_bg: Hsla,
    pub waveform: Hsla,
    pub playhead: Hsla,
    pub cut_fill: Hsla,
    pub cut_border: Hsla,
    pub cut_pending: Hsla,
}

impl StudioPalette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self::dark(),
            ThemeMode::Light => Self::light(),
        }
    }

    pub fn dark() -> Self {
        // Adobe Spectrum / Premiere Pro Dark neutral charcoal hierarchy + Cobalt Blue accent
        Self {
            is_dark: true,
            bg_root: rgb(0x111113).into(),
            bg_panel: rgb(0x1b1b1e).into(),
            bg_elevated: rgb(0x232327).into(),
            bg_hover: rgb(0x2d2d33).into(),
            bg_segmented: rgb(0x141417).into(),
            bg_stage: rgb(0x0c0c0e).into(),
            border: rgb(0x2b2b31).into(),
            border_bright: rgb(0x3e3e47).into(),
            text_main: rgb(0xebebef).into(),
            text_muted: rgb(0xa3a3ae).into(),
            text_dim: rgb(0x70707c).into(),
            primary: rgb(0x378ef0).into(),
            primary_hover: rgb(0x4b9cf5).into(),
            primary_bg: rgba(0x378ef024).into(),
            primary_border: rgba(0x378ef066).into(),
            primary_fg: rgb(0xffffff).into(),
            success: rgb(0x34c77b).into(),
            success_bg: rgba(0x34c77b1a).into(),
            success_border: rgba(0x34c77b4d).into(),
            warning: rgb(0xf0a732).into(),
            warning_bg: rgba(0xf0a7321c).into(),
            warning_border: rgba(0xf0a73254).into(),
            error: rgb(0xeb5757).into(),
            error_bg: rgba(0xeb57571f).into(),
            error_border: rgba(0xeb575759).into(),
            info: rgb(0x38bdf8).into(),
            info_bg: rgba(0x38bdf81c).into(),
            info_border: rgba(0x38bdf854).into(),
            cyan: rgb(0x22d3ee).into(),
            cyan_bg: rgba(0x22d3ee1a).into(),
            purple: rgb(0xa78bfa).into(),
            purple_bg: rgba(0xa78bfa1f).into(),
            waveform: rgb(0x378ef0).into(),
            playhead: rgb(0x378ef0).into(),
            cut_fill: rgba(0xeb575738).into(),
            cut_border: rgb(0xeb5757).into(),
            cut_pending: rgb(0xf87171).into(),
        }
    }

    pub fn light() -> Self {
        // Adobe Spectrum Light studio surface hierarchy
        Self {
            is_dark: false,
            bg_root: rgb(0xeaeaee).into(),
            bg_panel: rgb(0xf8f8fa).into(),
            bg_elevated: rgb(0xf0f0f3).into(),
            bg_hover: rgb(0xe5e5ea).into(),
            bg_segmented: rgb(0xe6e6eb).into(),
            bg_stage: rgb(0x101012).into(),
            border: rgb(0xdadadf).into(),
            border_bright: rgb(0xc4c4cc).into(),
            text_main: rgb(0x18181b).into(),
            text_muted: rgb(0x52525b).into(),
            text_dim: rgb(0x71717a).into(),
            primary: rgb(0x1473e6).into(),
            primary_hover: rgb(0x0d66d0).into(),
            primary_bg: rgba(0x1473e616).into(),
            primary_border: rgba(0x1473e654).into(),
            primary_fg: rgb(0xffffff).into(),
            success: rgb(0x16a34a).into(),
            success_bg: rgba(0x16a34a16).into(),
            success_border: rgba(0x16a34a48).into(),
            warning: rgb(0xd97706).into(),
            warning_bg: rgba(0xd9770618).into(),
            warning_border: rgba(0xd977064d).into(),
            error: rgb(0xdc2626).into(),
            error_bg: rgba(0xdc262616).into(),
            error_border: rgba(0xdc26264d).into(),
            info: rgb(0x0284c7).into(),
            info_bg: rgba(0x0284c716).into(),
            info_border: rgba(0x0284c74d).into(),
            cyan: rgb(0x0891b2).into(),
            cyan_bg: rgba(0x0891b216).into(),
            purple: rgb(0x7c3aed).into(),
            purple_bg: rgba(0x7c3aed16).into(),
            waveform: rgb(0x1473e6).into(),
            playhead: rgb(0x1473e6).into(),
            cut_fill: rgba(0xdc262630).into(),
            cut_border: rgb(0xdc2626).into(),
            cut_pending: rgb(0xef4444).into(),
        }
    }
}

pub fn color_with_alpha(hex: u32, alpha: f32) -> Hsla {
    let mut c: Hsla = rgb(hex).into();
    c.a = alpha.clamp(0.0, 1.0);
    c
}

pub fn neutral_overlay(alpha: f32) -> Hsla {
    hsla(0.0, 0.0, 0.0, alpha)
}

pub fn apply_studio_theme(mode: ThemeMode, window: Option<&mut Window>, cx: &mut App) {
    let kit_mode = match mode {
        ThemeMode::Dark => KitThemeMode::Dark,
        ThemeMode::Light => KitThemeMode::Light,
    };
    Theme::change(kit_mode, window, cx);
    let palette = StudioPalette::for_mode(mode);
    let theme = Theme::global_mut(cx);
    theme.font_family = KHMER_FONT_FAMILY.into();
    theme.colors.background = palette.bg_root;
    theme.colors.foreground = palette.text_main;
    theme.colors.primary = palette.primary;
    theme.colors.primary_foreground = palette.primary_fg;
    theme.colors.primary_hover = palette.primary_hover;
    theme.colors.secondary = palette.bg_elevated;
    theme.colors.secondary_hover = palette.bg_hover;
    theme.colors.border = palette.border;
    theme.colors.input = palette.border_bright;
    theme.colors.muted = palette.bg_elevated;
    theme.colors.muted_foreground = palette.text_muted;
    theme.colors.popover = palette.bg_panel;
    theme.colors.popover_foreground = palette.text_main;
}
