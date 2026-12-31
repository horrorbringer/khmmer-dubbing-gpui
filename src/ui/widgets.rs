use std::time::Duration;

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

/// Render a smooth GPU-animated Lucide spinner icon tinted with `color`.
pub fn studio_spinner(
    id: impl Into<ElementId>,
    size_px: f32,
    color: Hsla,
) -> AnyElement {
    let spin_id: ElementId = id.into();
    studio_svg(IconName::LoaderCircle, size_px)
        .text_color(color)
        .with_animation(
            spin_id,
            Animation::new(Duration::from_millis(850)).repeat(),
            |el, delta| el.with_transformation(Transformation::rotate(percentage(delta))),
        )
        .into_any_element()
}

/// Render a Lucide icon tinted with `color`, smoothly spinning `IconName::LoaderCircle` on GPU.
fn studio_svg_tinted(
    parent_id: &ElementId,
    icon: IconName,
    size_px: f32,
    color: Hsla,
) -> AnyElement {
    if matches!(icon, IconName::LoaderCircle) {
        studio_spinner(ElementId::Name(format!("{parent_id:?}-spin").into()), size_px, color)
    } else {
        studio_svg(icon, size_px).text_color(color).into_any_element()
    }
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
        .rounded(px(StudioTokens::RADIUS_SM))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(text)
        .text_size(px(11.5))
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
    let elem_id: ElementId = id.into();
    let icon_el = studio_svg_tinted(&elem_id, icon, StudioTokens::ICON_SM, text);

    let mut el = div()
        .id(elem_id)
        .h(px(StudioTokens::CONTROL_H_MD))
        .px(px(9.0))
        .rounded(px(StudioTokens::RADIUS_SM))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(text)
        .text_size(px(11.5))
        .font_weight(FontWeight::MEDIUM)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.0))
        .whitespace_nowrap()
        .child(icon_el)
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
    let elem_id: ElementId = id.into();
    let icon_el = studio_svg_tinted(&elem_id, icon, StudioTokens::ICON_SM, text);

    let mut el = div()
        .id(elem_id)
        .h(px(StudioTokens::CONTROL_H_MD))
        .min_w(px(StudioTokens::CONTROL_H_MD))
        .px(px(6.0))
        .rounded(px(StudioTokens::RADIUS_SM))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_color(text)
        .flex()
        .items_center()
        .justify_center()
        .child(icon_el);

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
        .rounded(px(StudioTokens::RADIUS_SM))
        .bg(if active {
            p.bg_hover
        } else {
            gpui_kit::transparent_black()
        })
        .text_size(px(11.5))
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

/// Tactile Adobe Spectrum on/off toggle switch (crisp contrast in both ON and OFF states).
pub fn studio_toggle(
    id: impl Into<ElementId>,
    checked: bool,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let track_bg = if checked { p.primary } else { p.bg_segmented };
    let track_border = if checked { p.primary } else { p.border_bright };
    let thumb_bg = if checked { p.primary_fg } else { p.text_muted };

    let mut el = div()
        .id(id)
        .w(px(32.0))
        .h(px(18.0))
        .px(px(2.0))
        .rounded(px(999.0))
        .bg(track_bg)
        .border_1()
        .border_color(track_border)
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

/// Compact tactile segmented control item with clear active elevation.
pub fn studio_segment_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let text_main = p.text_main;
    let mut el = div()
        .id(id)
        .h(px(24.0))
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
            p.bg_hover
        } else {
            gpui_kit::transparent_black()
        })
        .text_color(if active { p.text_main } else { p.text_muted })
        .when(active, |d| d.border_1().border_color(p.border_bright))
        .child(label.into());

    if disabled {
        el = el.opacity(0.4);
    } else {
        el = el.cursor_pointer().when(!active, |d| {
            d.hover(move |s| s.text_color(text_main))
        });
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

/// Adobe Spectrum panel tab button with crisp 2px bottom accent indicator.
pub fn panel_tab_btn(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    active: bool,
    disabled: bool,
    has_indicator: bool,
    p: &StudioPalette,
) -> Stateful<Div> {
    let hover_bg = p.bg_hover;
    let mut el = div()
        .id(id)
        .h_full()
        .px(px(10.0))
        .border_b_2()
        .border_color(if active {
            p.primary
        } else {
            gpui_kit::transparent_black()
        })
        .text_size(px(11.5))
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
        .whitespace_nowrap()
        .child(label.into())
        .when(has_indicator, |d| {
            d.child(div().size(px(5.0)).rounded(px(999.0)).bg(p.primary))
        });

    if disabled {
        el = el.opacity(0.4);
    } else {
        el = el.cursor_pointer().hover(move |s| {
            if active {
                s
            } else {
                s.bg(hover_bg)
            }
        });
    }
    el
}

/// Elevated panel card with subtle border.
pub fn studio_card(p: &StudioPalette) -> Div {
    div()
        .bg(p.bg_elevated)
        .border_1()
        .border_color(p.border)
        .rounded(px(StudioTokens::RADIUS_MD))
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

    let elem_id: ElementId = id.into();
    let mut left = div()
        .flex()
        .items_center()
        .gap(px(7.0))
        .min_w_0()
        .flex_1();

    if let Some(ic) = icon {
        left = left.child(studio_svg_tinted(&elem_id, ic, StudioTokens::ICON_SM, icon_fg));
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
        .id(elem_id)
        .w_full()
        .flex_shrink_0()
        .px(px(9.0))
        .py(px(4.5))
        .rounded(px(StudioTokens::RADIUS_SM))
        .bg(if active {
            p.primary_bg
        } else {
            gpui_kit::transparent_black()
        })
        .text_size(px(11.5))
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
