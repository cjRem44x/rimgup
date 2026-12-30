//! Colour themes for the app.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use eframe::egui::{self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Stroke, TextStyle, Vec2};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Theme {
    #[default]
    Midnight,
    /// Black with greens, silvers and greys, set in BigBlueTerm437.
    Terminal,
}

impl Theme {
    pub const ALL: [Theme; 2] = [Theme::Midnight, Theme::Terminal];

    pub fn label(self) -> &'static str {
        match self {
            Theme::Midnight => "Midnight",
            Theme::Terminal => "Terminal",
        }
    }
}

struct Palette {
    bg: Color32,
    panel: Color32,
    card: Color32,
    card_hover: Color32,
    border: Color32,
    text: Color32,
    muted: Color32,
    accent_text: Color32,
    accent: Color32,
    on_accent: Color32,
    accent_dim: Color32,
    selection: Color32,
    rail: Color32,
    good: Color32,
    warn: Color32,
    bad: Color32,
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

static MIDNIGHT: Palette = Palette {
    bg: rgb(0x0f1116),
    panel: rgb(0x161920),
    card: rgb(0x1d212b),
    card_hover: rgb(0x252a36),
    border: rgb(0x2a2f3c),
    text: rgb(0xe6e8ee),
    muted: rgb(0xa3aabc),
    accent_text: rgb(0xb39dfb),
    accent: rgb(0x8b5cf6),
    on_accent: Color32::WHITE,
    accent_dim: rgb(0x3b2c6b),
    selection: rgb(0x6d4bd8),
    rail: rgb(0x3a4152),
    good: rgb(0x34d399),
    warn: rgb(0xfbbf24),
    bad: rgb(0xf87171),
};

static TERMINAL: Palette = Palette {
    bg: rgb(0x000000),
    panel: rgb(0x000000),
    card: rgb(0x0b0f0c),
    card_hover: rgb(0x161d18),
    border: rgb(0x3a423c),
    text: rgb(0xd0d4d1),
    muted: rgb(0x98a09a),
    accent_text: rgb(0x5cf08a),
    accent: rgb(0x33d167),
    on_accent: Color32::BLACK,
    accent_dim: rgb(0x0f3a1e),
    selection: rgb(0x1a6b35),
    rail: rgb(0x3f4741),
    good: rgb(0x5cf08a),
    warn: rgb(0xe0c050),
    bad: rgb(0xff6b6b),
};

/// The active theme, as an index into [`Theme::ALL`].
static ACTIVE: AtomicU8 = AtomicU8::new(0);

pub fn active() -> Theme {
    Theme::ALL[ACTIVE.load(Ordering::Relaxed) as usize]
}

fn palette() -> &'static Palette {
    match active() {
        Theme::Midnight => &MIDNIGHT,
        Theme::Terminal => &TERMINAL,
    }
}

pub fn bg() -> Color32 {
    palette().bg
}
pub fn panel() -> Color32 {
    palette().panel
}
pub fn card_fill() -> Color32 {
    palette().card
}
pub fn card_hover() -> Color32 {
    palette().card_hover
}
pub fn border() -> Color32 {
    palette().border
}
pub fn text() -> Color32 {
    palette().text
}
pub fn muted() -> Color32 {
    palette().muted
}
/// Accent tuned for text on dark cards.
pub fn accent_text() -> Color32 {
    palette().accent_text
}
pub fn accent() -> Color32 {
    palette().accent
}
/// Text on top of the accent colour.
pub fn on_accent() -> Color32 {
    palette().on_accent
}
pub fn accent_dim() -> Color32 {
    palette().accent_dim
}
pub fn good() -> Color32 {
    palette().good
}
pub fn warn() -> Color32 {
    palette().warn
}
pub fn bad() -> Color32 {
    palette().bad
}

/// Corner rounding; the terminal theme is square.
pub fn round(radius: u8) -> CornerRadius {
    CornerRadius::same(if active() == Theme::Terminal { 0 } else { radius })
}

/// Line height for wrapped text: BigBlueTerm437 has no spacing of its own between lines.
pub fn line_height(size: f32) -> Option<f32> {
    (active() == Theme::Terminal).then_some((size * 1.2).round())
}

/// Finds the first of `names` in the user's or the system's font folders.
fn find_font(names: &[&str]) -> Option<PathBuf> {
    fn search(dir: &Path, name: &str) -> Option<PathBuf> {
        let entries: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).collect();
        entries
            .iter()
            .find(|p| p.file_name().is_some_and(|f| f == name))
            .cloned()
            .or_else(|| entries.iter().filter(|p| p.is_dir()).find_map(|d| search(d, name)))
    }
    let dirs = [dirs::font_dir(), Some("/usr/local/share/fonts".into()), Some("/usr/share/fonts".into())];
    names.iter().find_map(|n| dirs.iter().flatten().find_map(|d| search(d, n)))
}

/// egui's fonts, led by BigBlueTerm437 in the terminal theme. Without it installed, that theme
/// uses the built-in monospace font. The built-in fonts always supply missing symbols.
fn fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    if active() != Theme::Terminal {
        return fonts;
    }
    let file = find_font(&["BigBlueTerm437NerdFontMono-Regular.ttf", "BigBlueTerm437NerdFont-Regular.ttf"]);
    let name = match file.and_then(|p| std::fs::read(p).ok()) {
        Some(data) => {
            let data = FontData::from_owned(data).tweak(egui::FontTweak { scale: FONT_SCALE, ..Default::default() });
            fonts.font_data.insert("bigblue".into(), Arc::new(data));
            "bigblue".to_string()
        }
        None => fonts.families[&FontFamily::Monospace][0].clone(),
    };
    for family in fonts.families.values_mut() {
        family.retain(|f| *f != name);
        family.insert(0, name.clone());
    }
    fonts
}

/// The font is wider than the default one, so it is drawn a little smaller to fit the layout.
const FONT_SCALE: f32 = 0.92;

/// Switches to `theme` and restyles the whole app.
pub fn apply(ctx: &egui::Context, theme: Theme) {
    ACTIVE.store(Theme::ALL.iter().position(|t| *t == theme).unwrap_or(0) as u8, Ordering::Relaxed);
    ctx.set_fonts(fonts());
    let mut style = (*ctx.global_style()).clone();
    style.visuals = egui::Visuals::dark();
    let v = &mut style.visuals;
    v.panel_fill = panel();
    v.window_fill = panel();
    v.extreme_bg_color = bg();
    v.faint_bg_color = card_fill();
    v.code_bg_color = card_fill();
    v.window_stroke = Stroke::new(1.0, border());
    v.window_corner_radius = round(10);
    v.menu_corner_radius = round(8);
    v.override_text_color = Some(text());
    v.hyperlink_color = accent();
    v.warn_fg_color = warn();
    v.error_fg_color = bad();
    // Also the filled part of sliders, so it must stand out from the rail.
    v.selection.bg_fill = palette().selection;
    v.selection.stroke = Stroke::new(1.0, accent());
    v.slider_trailing_fill = true;

    let radius = round(7);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = panel();
    w.noninteractive.weak_bg_fill = panel();
    w.noninteractive.bg_stroke = Stroke::new(1.0, border());
    w.noninteractive.fg_stroke = Stroke::new(1.0, muted());
    for (wv, fill) in [(&mut w.inactive, card_fill()), (&mut w.hovered, card_hover()), (&mut w.active, accent_dim()), (&mut w.open, card_hover())] {
        wv.bg_fill = fill;
        wv.weak_bg_fill = fill;
        wv.corner_radius = radius;
        wv.bg_stroke = Stroke::new(1.0, border());
        wv.fg_stroke = Stroke::new(1.5, text());
        wv.expansion = 0.0;
    }
    w.hovered.bg_stroke = Stroke::new(1.0, accent().gamma_multiply(0.6));
    w.active.bg_stroke = Stroke::new(1.0, accent());
    // Slider rails and checkboxes: visibly lighter than the cards they sit on.
    w.inactive.bg_fill = palette().rail;
    w.inactive.fg_stroke = Stroke::new(1.5, text());
    w.noninteractive.fg_stroke = Stroke::new(1.0, text());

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
        .fill(card_fill())
        .stroke(Stroke::new(1.0, border()))
        .corner_radius(round(10))
        .inner_margin(Margin::same(12))
}
