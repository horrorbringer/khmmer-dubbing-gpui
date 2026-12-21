use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::theme::StudioPalette;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillVariant {
    Default,
    Primary,
    PrimaryGhost,
    Danger,
    DangerGhost,
    WarningGhost,
    SuccessGhost,
    Subtle,
}

/// Compact, crisp tactile button matching the Khmer Dub Studio aesthetic.
pub fn studio_btn(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    variant: PillVariant,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let (bg, hover_bg, border, text) = match variant {
        PillVariant::Default => (p.bg_elevated, p.bg_hover, p.border, p.text_main),
        PillVariant::Primary => (p.primary, p.primary_hover, p.primary, p.primary_fg),
        PillVariant::PrimaryGhost => (p.primary_bg, p.primary_bg, p.primary_border, p.primary),
        PillVariant::Danger => (p.error, p.error, p.error, rgb(0xffffff).into()),
        PillVariant::DangerGhost => (p.error_bg, p.error_bg, p.error_border, p.error),
        PillVariant::WarningGhost => (p.warning_bg, p.warning_bg, p.warning_border, p.warning),
        PillVariant::SuccessGhost => (p.success_bg, p.success_bg, p.success_border, p.success),
        PillVariant::Subtle => (
            gpui_kit::transparent_black(),
            p.bg_hover,
            gpui_kit::transparent_black(),
            p.text_muted,
        ),
    };

    let mut el = div()
        .id(id)
        .h(px(26.0))
        .px(px(9.0))
        .rounded(px(6.0))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(text)
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.0))
        .whitespace_nowrap()
        .child(label.into());

    if disabled {
        el = el.opacity(0.45);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(hover_bg));
    }
    el
}

/// Compact square icon-only or symbol button.
pub fn studio_icon_btn(
    id: impl Into<ElementId>,
    symbol: impl Into<SharedString>,
    variant: PillVariant,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    studio_btn(id, symbol, variant, disabled, p)
        .px(px(6.0))
        .min_w(px(26.0))
}

/// Clean borderless inline selector for toolbars (value + muted chevron).
pub fn studio_select(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let hover_bg = p.bg_hover;
    let mut el = div()
        .id(id)
        .h(px(26.0))
        .px(px(7.0))
        .rounded(px(6.0))
        .bg(if active {
            p.bg_hover
        } else {
            gpui_kit::transparent_black()
        })
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .text_color(if active { p.primary } else { p.text_main })
        .flex()
        .items_center()
        .gap(px(4.0))
        .whitespace_nowrap()
        .child(label.into())
        .child(
            div()
                .text_size(px(10.0))
                .text_color(if active { p.primary } else { p.text_dim })
                .child("▾"),
        );

    if disabled {
        el = el.opacity(0.45);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(hover_bg));
    }
    el
}

/// Subtle 1px vertical toolbar divider.
pub fn toolbar_sep(p: &StudioPalette) -> Div {
    div()
        .w(px(1.0))
        .h(px(13.0))
        .mx(px(2.0))
        .bg(p.border)
        .flex_shrink_0()
}

/// Small pill badge/tag.
pub fn studio_tag(
    label: impl Into<SharedString>,
    fg: Hsla,
    bg: Hsla,
    border: Hsla,
) -> Div {
    div()
        .px(px(6.0))
        .py(px(1.5))
        .rounded(px(5.0))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(fg)
        .text_size(px(11.0))
        .font_weight(FontWeight::MEDIUM)
        .whitespace_nowrap()
        .child(label.into())
}

/// Tactile compact on/off toggle switch.
pub fn studio_toggle(
    id: impl Into<ElementId>,
    checked: bool,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let track_bg = if checked { p.primary } else { p.border_bright };
    let thumb_bg = if checked { p.primary_fg } else { p.bg_panel };

    let mut el = div()
        .id(id)
        .w(px(30.0))
        .h(px(16.0))
        .px(px(2.0))
        .rounded(px(999.0))
        .bg(track_bg)
        .flex()
        .items_center()
        .when(checked, |d| d.justify_end())
        .when(!checked, |d| d.justify_start())
        .child(div().size(px(12.0)).rounded(px(999.0)).bg(thumb_bg));

    if disabled {
        el = el.opacity(0.45);
    } else {
        el = el.cursor_pointer();
    }
    el
}

/// Compact segmented control item.
pub fn studio_segment_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let mut el = div()
        .id(id)
        .h(px(22.0))
        .px(px(8.0))
        .rounded(px(5.0))
        .text_size(px(11.5))
        .font_weight(if active {
            FontWeight::SEMIBOLD
        } else {
            FontWeight::MEDIUM
        })
        .flex()
        .items_center()
        .justify_center()
        .whitespace_nowrap()
        .bg(if active { p.bg_panel } else { gpui_kit::transparent_black() })
        .text_color(if active { p.text_main } else { p.text_muted })
        .when(active, |d| d.border_1().border_color(p.border))
        .child(label.into());

    if disabled {
        el = el.opacity(0.4);
    } else {
        el = el.cursor_pointer();
    }
    el
}

/// Interactive horizontal progress / scrubber bar (pure GPU divs, click-to-set).
pub fn studio_bar(pct: f32, fill: Hsla, track: Hsla, height: f32) -> Div {
    let clamped = pct.clamp(0.0, 1.0);
    div()
        .w_full()
        .h(px(height))
        .rounded(px(999.0))
        .bg(track)
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(relative(clamped))
                .rounded(px(999.0))
                .bg(fill),
        )
}

/// Elevated panel card with subtle border.
pub fn studio_card(p: &StudioPalette) -> Div {
    div()
        .bg(p.bg_elevated)
        .border_1()
        .border_color(p.border)
        .rounded(px(8.0))
        .p(px(8.0))
}

/// Popup menu row item.
pub fn menu_row(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    disabled: bool,
    danger: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let hover = p.bg_hover;
    let mut el = div()
        .id(id)
        .w_full()
        .px(px(10.0))
        .py(px(6.0))
        .rounded(px(5.0))
        .text_size(px(12.0))
        .text_color(if danger { p.error } else { p.text_main })
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .whitespace_nowrap()
        .child(label.into());

    if disabled {
        el = el.opacity(0.4);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(hover));
    }
    el
}
