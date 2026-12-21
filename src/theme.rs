use gpui_kit::{App, Hsla, Window, hsla, rgb, rgba};
use gpui_kit::component::{Theme, ThemeMode as KitThemeMode};

use crate::models::ThemeMode;

pub const KHMER_FONT_FAMILY: &str = "Kantumruy Pro";
pub const MONO_FONT_FAMILY: &str = "monospace";

/// Shared layout & sizing scale for all studio surfaces and controls.
#[allow(dead_code)]
pub struct StudioTokens;

#[allow(dead_code)]
impl StudioTokens {
    pub const HEADER_H: f32 = 52.0;
    pub const BAR_H: f32 = 38.0;
    pub const CONTROL_H_SM: f32 = 22.0;
    pub const CONTROL_H_MD: f32 = 26.0;
    pub const RADIUS_SM: f32 = 5.0;
    pub const RADIUS_MD: f32 = 7.0;
    pub const RADIUS_LG: f32 = 10.0;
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
        Self {
            is_dark: true,
            bg_root: rgb(0x0a0a0a).into(),
            bg_panel: rgb(0x111112).into(),
            bg_elevated: rgb(0x18181b).into(),
            bg_hover: rgb(0x222226).into(),
            bg_segmented: rgb(0x161618).into(),
            bg_stage: rgb(0x050505).into(),
            border: rgb(0x26262a).into(),
            border_bright: rgb(0x3f3f46).into(),
            text_main: rgb(0xededed).into(),
            text_muted: rgb(0xa1a1aa).into(),
            text_dim: rgb(0x71717a).into(),
            primary: rgb(0xfab283).into(),
            primary_hover: rgb(0xfbc5a0).into(),
            primary_bg: rgba(0xfab2831e).into(),
            primary_border: rgba(0xfab28358).into(),
            primary_fg: rgb(0x0a0a0a).into(),
            success: rgb(0x7fd88f).into(),
            success_bg: rgba(0x7fd88f1c).into(),
            success_border: rgba(0x7fd88f4d).into(),
            warning: rgb(0xfbbf24).into(),
            warning_bg: rgba(0xfbbf241c).into(),
            warning_border: rgba(0xfbbf2454).into(),
            error: rgb(0xe06c75).into(),
            error_bg: rgba(0xe06c7520).into(),
            error_border: rgba(0xe06c7559).into(),
            info: rgb(0x38bdf8).into(),
            info_bg: rgba(0x38bdf81e).into(),
            info_border: rgba(0x38bdf854).into(),
            cyan: rgb(0x22d3ee).into(),
            cyan_bg: rgba(0x22d3ee1c).into(),
            purple: rgb(0xc084fc).into(),
            purple_bg: rgba(0xa855f720).into(),
            waveform: rgb(0x3b82f6).into(),
            playhead: rgb(0xef4444).into(),
            cut_fill: rgba(0xef44443d).into(),
            cut_border: rgb(0xef4444).into(),
            cut_pending: rgb(0xf87171).into(),
        }
    }

    pub fn light() -> Self {
        Self {
            is_dark: false,
            bg_root: rgb(0xf7f7f8).into(),
            bg_panel: rgb(0xffffff).into(),
            bg_elevated: rgb(0xf3f3f5).into(),
            bg_hover: rgb(0xececef).into(),
            bg_segmented: rgb(0xebebee).into(),
            bg_stage: rgb(0x0a0a0a).into(),
            border: rgb(0xe4e4e7).into(),
            border_bright: rgb(0xd4d4d8).into(),
            text_main: rgb(0x18181b).into(),
            text_muted: rgb(0x52525b).into(),
            text_dim: rgb(0x71717a).into(),
            primary: rgb(0xd97706).into(),
            primary_hover: rgb(0xb45309).into(),
            primary_bg: rgba(0xd9770616).into(),
            primary_border: rgba(0xd9770654).into(),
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
            purple: rgb(0x9333ea).into(),
            purple_bg: rgba(0x9333ea16).into(),
            waveform: rgb(0x1677ff).into(),
            playhead: rgb(0xdc2626).into(),
            cut_fill: rgba(0xdc262633).into(),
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
