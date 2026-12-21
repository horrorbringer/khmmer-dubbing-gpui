use gpui_kit::assets::IconName;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::theme::{StudioPalette, StudioTokens};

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

fn variant_colors(variant: PillVariant, p: &StudioPalette) -> (Hsla, Hsla, Hsla, Hsla) {
    match variant {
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
    }
}

/// Crisp vector Lucide icon tinted with the current text color (or override with `.text_color(...)`).
pub fn studio_svg(icon: IconName, size_px: f32) -> Svg {
    svg()
        .path(icon.path())
        .size(px(size_px))
        .flex_shrink_0()
}

/// Attach a themed `gpui-kit` tooltip to any stateful element.
pub fn with_tooltip(el: Stateful<Div>, label: &'static str) -> Stateful<Div> {
    el.tooltip(move |window, cx| Tooltip::new(label).build(window, cx))
}

/// Attach a themed `gpui-kit` tooltip with dynamic text.
#[allow(dead_code)]
pub fn with_tooltip_str(el: Stateful<Div>, label: impl Into<SharedString>) -> Stateful<Div> {
    let text: SharedString = label.into();
    el.tooltip(move |window, cx| Tooltip::new(text.clone()).build(window, cx))
}

/// Attach a themed `gpui-kit` tooltip that also renders the bound keyboard shortcut badge.
pub fn with_action_tooltip<A: Action + Clone>(
    el: Stateful<Div>,
    label: &'static str,
    action: A,
    context: Option<&'static str>,
) -> Stateful<Div> {
    el.tooltip(move |window, cx| {
        Tooltip::new(label)
            .action(&action, context)
            .build(window, cx)
    })
}

/// Compact, crisp tactile button matching the Khmer Dub Studio aesthetic.
pub fn studio_btn(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    variant: PillVariant,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let (bg, hover_bg, border, text) = variant_colors(variant, p);

    let mut el = div()
        .id(id)
        .h(px(StudioTokens::CONTROL_H_MD))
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

/// Compact tactile button with a leading Lucide SVG icon and text label.
pub fn studio_btn_icon(
    id: impl Into<ElementId>,
    icon: IconName,
    label: impl Into<SharedString>,
    variant: PillVariant,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let (bg, hover_bg, border, text) = variant_colors(variant, p);

    let mut el = div()
        .id(id)
        .h(px(StudioTokens::CONTROL_H_MD))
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
        .child(studio_svg(icon, StudioTokens::ICON_SM).text_color(text))
        .child(label.into());

    if disabled {
        el = el.opacity(0.45);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(hover_bg));
    }
    el
}

/// Compact square text/symbol button (e.g. `CC`, `1.25x`).
pub fn studio_icon_btn(
    id: impl Into<ElementId>,
    symbol: impl Into<SharedString>,
    variant: PillVariant,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    studio_btn(id, symbol, variant, disabled, p)
        .px(px(6.0))
        .min_w(px(StudioTokens::CONTROL_H_MD))
}

/// Compact square vector icon button using Lucide SVG icons.
pub fn studio_icon_btn_svg(
    id: impl Into<ElementId>,
    icon: IconName,
    variant: PillVariant,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let (bg, hover_bg, border, text) = variant_colors(variant, p);

    let mut el = div()
        .id(id)
        .h(px(StudioTokens::CONTROL_H_MD))
        .min_w(px(StudioTokens::CONTROL_H_MD))
        .px(px(6.0))
        .rounded(px(6.0))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(text)
        .flex()
        .items_center()
        .justify_center()
        .child(studio_svg(icon, StudioTokens::ICON_SM).text_color(text));

    if disabled {
        el = el.opacity(0.45);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(hover_bg));
    }
    el
}

/// Clean borderless inline selector for toolbars (value + Lucide chevron).
pub fn studio_select(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let hover_bg = p.bg_hover;
    let chevron_color = if active { p.primary } else { p.text_dim };
    let mut el = div()
        .id(id)
        .h(px(StudioTokens::CONTROL_H_MD))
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
        .child(studio_svg(IconName::ChevronDown, StudioTokens::ICON_XS).text_color(chevron_color));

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
        .rounded(px(StudioTokens::RADIUS_SM))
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
        .h(px(StudioTokens::CONTROL_H_SM))
        .px(px(8.0))
        .rounded(px(StudioTokens::RADIUS_SM))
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
        .bg(if active {
            p.bg_panel
        } else {
            gpui_kit::transparent_black()
        })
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
    menu_row_icon(id, None, label, false, disabled, danger, p)
}

/// Popup menu row item with optional Lucide leading icon and active check state.
pub fn menu_row_icon(
    id: impl Into<ElementId>,
    icon: Option<IconName>,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    danger: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let hover = p.bg_hover;
    let fg = if danger {
        p.error
    } else if active {
        p.primary
    } else {
        p.text_main
    };
    let icon_fg = if danger {
        p.error
    } else if active {
        p.primary
    } else {
        p.text_muted
    };

    let mut left = div()
        .flex()
        .items_center()
        .gap(px(7.0))
        .min_w_0()
        .flex_1();

    if let Some(ic) = icon {
        left = left.child(studio_svg(ic, StudioTokens::ICON_SM).text_color(icon_fg));
    }

    left = left.child(
        div()
            .min_w_0()
            .overflow_hidden()
            .text_ellipsis()
            .whitespace_nowrap()
            .child(label.into()),
    );

    let mut el = div()
        .id(id)
        .w_full()
        .px(px(9.0))
        .py(px(6.0))
        .rounded(px(StudioTokens::RADIUS_SM))
        .bg(if active {
            p.primary_bg
        } else {
            gpui_kit::transparent_black()
        })
        .text_size(px(12.0))
        .font_weight(if active {
            FontWeight::MEDIUM
        } else {
            FontWeight::NORMAL
        })
        .text_color(fg)
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .whitespace_nowrap()
        .child(left)
        .when(active, |d| {
            d.child(studio_svg(IconName::Check, StudioTokens::ICON_SM).text_color(p.primary))
        });

    if disabled {
        el = el.opacity(0.4);
    } else {
        el = el.cursor_pointer().hover(move |s| s.bg(hover));
    }
    el
}
