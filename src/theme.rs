//! Dark theme for the app.

use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Margin, Stroke, TextStyle, Vec2};

pub const BG: Color32 = Color32::from_rgb(0x0f, 0x11, 0x16);
pub const PANEL: Color32 = Color32::from_rgb(0x16, 0x19, 0x20);
pub const CARD: Color32 = Color32::from_rgb(0x1d, 0x21, 0x2b);
pub const CARD_HOVER: Color32 = Color32::from_rgb(0x25, 0x2a, 0x36);
pub const BORDER: Color32 = Color32::from_rgb(0x2a, 0x2f, 0x3c);
pub const TEXT: Color32 = Color32::from_rgb(0xe6, 0xe8, 0xee);
pub const MUTED: Color32 = Color32::from_rgb(0xa3, 0xaa, 0xbc);
/// Accent tuned for text on dark cards.
pub const ACCENT_TEXT: Color32 = Color32::from_rgb(0xb3, 0x9d, 0xfb);
pub const ACCENT: Color32 = Color32::from_rgb(0x8b, 0x5c, 0xf6);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(0x3b, 0x2c, 0x6b);
pub const GOOD: Color32 = Color32::from_rgb(0x34, 0xd3, 0x99);
pub const WARN: Color32 = Color32::from_rgb(0xfb, 0xbf, 0x24);
pub const BAD: Color32 = Color32::from_rgb(0xf8, 0x71, 0x71);

pub fn apply(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.visuals = egui::Visuals::dark();
    let v = &mut style.visuals;
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = BG;
    v.faint_bg_color = CARD;
    v.code_bg_color = CARD;
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = ACCENT;
    v.warn_fg_color = WARN;
    v.error_fg_color = BAD;
    // Also the filled part of sliders, so it must stand out from the rail.
    v.selection.bg_fill = Color32::from_rgb(0x6d, 0x4b, 0xd8);
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.slider_trailing_fill = true;

    let radius = CornerRadius::same(7);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = PANEL;
    w.noninteractive.weak_bg_fill = PANEL;
    w.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    w.noninteractive.fg_stroke = Stroke::new(1.0, MUTED);
    for (wv, fill) in [(&mut w.inactive, CARD), (&mut w.hovered, CARD_HOVER), (&mut w.active, ACCENT_DIM), (&mut w.open, CARD_HOVER)] {
        wv.bg_fill = fill;
        wv.weak_bg_fill = fill;
        wv.corner_radius = radius;
        wv.bg_stroke = Stroke::new(1.0, BORDER);
        wv.fg_stroke = Stroke::new(1.5, TEXT);
        wv.expansion = 0.0;
    }
    w.hovered.bg_stroke = Stroke::new(1.0, ACCENT.gamma_multiply(0.6));
    w.active.bg_stroke = Stroke::new(1.0, ACCENT);
    // Slider rails and checkboxes: visibly lighter than the cards they sit on.
    w.inactive.bg_fill = Color32::from_rgb(0x3a, 0x41, 0x52);
    w.inactive.fg_stroke = Stroke::new(1.5, TEXT);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);

    let s = &mut style.spacing;
    s.item_spacing = Vec2::new(8.0, 8.0);
    s.button_padding = Vec2::new(12.0, 6.0);
    s.interact_size.y = 30.0;
    s.menu_margin = Margin::same(8);
    s.slider_width = 180.0;

    style.text_styles = [
        (TextStyle::Heading, FontId::new(20.0, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(14.0, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(14.0, FontFamily::Proportional)),
        (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace)),
    ]
    .into();
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}

/// A rounded "card" container.
pub fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD)
        .stroke(Stroke::new(1.0, BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(12))
}
