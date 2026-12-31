//! Manual photo adjustments, applied before and/or after the AI upscale.
//!
//! Everything runs on in-memory float planes; nothing is cached or written to disk. Spatial
//! settings (sharpen radius, colour-noise radius) are in pixels of the image they are applied to;
//! previews pass a `scale` (preview pixels per real pixel) so they match the final export.

use image::RgbaImage;
use rayon::prelude::*;

/// Edits for one image: `pre` runs on the source before the model, `post` on the upscaled result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Edits {
    pub pre: Stage,
    pub post: Stage,
}

impl Edits {
    pub fn is_identity(&self) -> bool {
        self.pre.is_identity() && self.post.is_identity()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Rgb,
    R,
    G,
    B,
}

impl Channel {
    pub const ALL: [Channel; 4] = [Channel::Rgb, Channel::R, Channel::G, Channel::B];

    pub fn label(self) -> &'static str {
        match self {
            Channel::Rgb => "RGB",
            Channel::R => "Red",
            Channel::G => "Green",
            Channel::B => "Blue",
        }
    }
}

/// Tone curves: control points (x, y in 0..=1) for the master curve and each channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Curves {
    pub points: [Vec<[f32; 2]>; 4],
}

impl Default for Curves {
    fn default() -> Self {
        Curves { points: std::array::from_fn(|_| vec![[0.0, 0.0], [1.0, 1.0]]) }
    }
}

impl Curves {
    pub fn get(&self, c: Channel) -> &Vec<[f32; 2]> {
        &self.points[c as usize]
    }
    pub fn get_mut(&mut self, c: Channel) -> &mut Vec<[f32; 2]> {
        &mut self.points[c as usize]
    }
    pub fn is_identity(&self) -> bool {
        self.points.iter().all(|p| is_identity_curve(p))
    }
}

pub fn is_identity_curve(p: &[[f32; 2]]) -> bool {
    p.iter().all(|q| (q[0] - q[1]).abs() < 1e-4)
}

/// A colour filter applied after every other tone and colour setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorTone {
    #[default]
    None,
    Monochrome,
    Inverted,
    Warm,
    Cool,
    Vintage,
    Sepia,
    Faded,
    TealOrange,
    Cyanotype,
    Duotone,
    Phosphor,
}

impl ColorTone {
    pub const ALL: [ColorTone; 12] = [
        ColorTone::None,
        ColorTone::Monochrome,
        ColorTone::Inverted,
        ColorTone::Warm,
        ColorTone::Cool,
        ColorTone::Vintage,
        ColorTone::Sepia,
        ColorTone::Faded,
        ColorTone::TealOrange,
        ColorTone::Cyanotype,
        ColorTone::Duotone,
        ColorTone::Phosphor,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ColorTone::None => "None",
            ColorTone::Monochrome => "Mono",
            ColorTone::Inverted => "Inverted",
            ColorTone::Warm => "Warm",
            ColorTone::Cool => "Cool",
            ColorTone::Vintage => "Vintage",
            ColorTone::Sepia => "Sepia",
            ColorTone::Faded => "Faded",
            ColorTone::TealOrange => "Teal+Orange",
            ColorTone::Cyanotype => "Cyanotype",
            ColorTone::Duotone => "Duotone",
            ColorTone::Phosphor => "Phosphor",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            ColorTone::None => "No colour filter",
            ColorTone::Monochrome => "Monochrome: black and white",
            ColorTone::Inverted => "Negative: every colour reversed",
            ColorTone::Warm => "Golden, sunlit colours",
            ColorTone::Cool => "Blue, wintry colours",
            ColorTone::Vintage => "Muted colours, soft blacks and cream whites",
            ColorTone::Sepia => "Brown, like an old photograph",
            ColorTone::Faded => "Washed out, with grey blacks",
            ColorTone::TealOrange => "Teal shadows and orange highlights",
            ColorTone::Cyanotype => "Deep blue print on white",
            ColorTone::Duotone => "Purple shadows to yellow highlights",
            ColorTone::Phosphor => "Green, like an old monitor",
        }
    }

    /// Maps one colour, with all values in 0..=1.
    #[inline]
    fn map(self, c: [f32; 3]) -> [f32; 3] {
        let l = luma(c);
        let muted = |keep: f32| c.map(|v| l + (v - l) * keep);
        match self {
            ColorTone::None => c,
            ColorTone::Monochrome => [l; 3],
            ColorTone::Inverted => c.map(|v| 1.0 - v),
            ColorTone::Warm => [c[0].powf(0.82), c[1].powf(0.96), c[2].powf(1.25)],
            ColorTone::Cool => [c[0].powf(1.25), c[1], c[2].powf(0.8)],
            ColorTone::Vintage => {
                let m = muted(0.65);
                [0.07 + 0.90 * m[0], 0.05 + 0.86 * m[1], 0.11 + 0.66 * m[2]]
            }
            ColorTone::Sepia => ramp(l, [0.07, 0.04, 0.02], [0.58, 0.43, 0.29], [1.0, 0.95, 0.83]),
            ColorTone::Faded => muted(0.7).map(|v| 0.13 + 0.77 * v),
            ColorTone::TealOrange => {
                let (teal, orange) = ([-0.14, 0.03, 0.10], [0.13, 0.02, -0.14]);
                // Strongest in the midtones, so black and white stay neutral.
                let k = 4.0 * l * (1.0 - l);
                std::array::from_fn(|i| c[i] + k * (teal[i] + (orange[i] - teal[i]) * l))
            }
            ColorTone::Cyanotype => ramp(l, [0.02, 0.08, 0.20], [0.20, 0.45, 0.66], [0.94, 0.97, 0.98]),
            ColorTone::Duotone => ramp(l, [0.15, 0.05, 0.32], [0.85, 0.27, 0.45], [1.0, 0.90, 0.55]),
            ColorTone::Phosphor => ramp(l, [0.0, 0.04, 0.01], [0.10, 0.58, 0.24], [0.76, 1.0, 0.80]),
        }
    }
}

/// Colours a brightness of 0..=1 from `dark` through `mid` to `light`.
#[inline]
fn ramp(l: f32, dark: [f32; 3], mid: [f32; 3], light: [f32; 3]) -> [f32; 3] {
    let (a, b, t) = if l < 0.5 { (dark, mid, l * 2.0) } else { (mid, light, l * 2.0 - 1.0) };
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// A ready-made look. It fills in the ordinary settings, which can then be fine-tuned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Original,
    Vivid,
    Soft,
    Hdr,
    Portrait,
    Landscape,
    Cinematic,
    Golden,
    Moonlight,
    Retro,
    Noir,
    Matte,
}

impl Style {
    pub const ALL: [Style; 12] = [
        Style::Original,
        Style::Vivid,
        Style::Soft,
        Style::Hdr,
        Style::Portrait,
        Style::Landscape,
        Style::Cinematic,
        Style::Golden,
        Style::Moonlight,
        Style::Retro,
        Style::Noir,
        Style::Matte,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Style::Original => "Original",
            Style::Vivid => "Vivid",
            Style::Soft => "Soft",
            Style::Hdr => "HDR",
            Style::Portrait => "Portrait",
            Style::Landscape => "Landscape",
            Style::Cinematic => "Cinematic",
            Style::Golden => "Golden",
            Style::Moonlight => "Moonlight",
            Style::Retro => "Retro",
            Style::Noir => "Noir",
            Style::Matte => "Matte",
        }
    }

    /// `stage` with this look. Rotation, noise reduction and levels correct the photo itself, so
    /// they are kept; everything that makes up a look is replaced.
    pub fn applied_to(self, stage: &Stage) -> Stage {
        let s = Stage {
            rotate: stage.rotate,
            flip_h: stage.flip_h,
            flip_v: stage.flip_v,
            denoise: stage.denoise,
            denoise_color: stage.denoise_color,
            denoise_detail: stage.denoise_detail,
            black: stage.black,
            white: stage.white,
            gamma: stage.gamma,
            ..Stage::default()
        };
        match self {
            Style::Original => s,
            Style::Vivid => Stage { contrast: 18.0, vibrance: 40.0, saturation: 8.0, clarity: 15.0, ..s },
            Style::Soft => Stage { exposure: 0.1, contrast: -20.0, highlights: -10.0, shadows: 20.0, clarity: -35.0, ..s },
            Style::Hdr => Stage { contrast: 10.0, highlights: -60.0, shadows: 60.0, vibrance: 25.0, clarity: 60.0, ..s },
            Style::Portrait => {
                Stage { exposure: 0.1, highlights: -15.0, shadows: 18.0, temperature: 8.0, vibrance: 10.0, clarity: -15.0, ..s }
            }
            Style::Landscape => {
                Stage { contrast: 12.0, highlights: -25.0, temperature: -4.0, vibrance: 40.0, clarity: 30.0, sharpen: 40.0, ..s }
            }
            Style::Cinematic => {
                Stage { contrast: 25.0, highlights: -20.0, saturation: -8.0, tone: ColorTone::TealOrange, tone_amount: 80.0, ..s }
            }
            Style::Golden => {
                Stage { exposure: 0.15, shadows: 15.0, vibrance: 15.0, tone: ColorTone::Warm, tone_amount: 75.0, ..s }
            }
            Style::Moonlight => {
                Stage { exposure: -0.6, contrast: 15.0, saturation: -30.0, tone: ColorTone::Cool, tone_amount: 85.0, ..s }
            }
            Style::Retro => Stage { contrast: 20.0, temperature: 6.0, tone: ColorTone::Vintage, tone_amount: 85.0, ..s },
            Style::Noir => Stage { contrast: 60.0, shadows: -30.0, clarity: 35.0, tone: ColorTone::Monochrome, ..s },
            Style::Matte => Stage { contrast: 12.0, vibrance: 10.0, tone: ColorTone::Faded, tone_amount: 75.0, ..s },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    /// Quarter turns clockwise.
    pub rotate: u8,
    pub flip_h: bool,
    pub flip_v: bool,

    /// Luminance noise reduction, 0..=100.
    pub denoise: f32,
    /// Colour (chroma) noise reduction, 0..=100.
    pub denoise_color: f32,
    /// How much fine detail luminance denoising keeps, 0..=100.
    pub denoise_detail: f32,

    /// Input levels, 0..=1, and midtone gamma.
    pub black: f32,
    pub white: f32,
    pub gamma: f32,

    /// Stops.
    pub exposure: f32,
    /// The rest are -100..=100 (hue is degrees).
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub hue: f32,

    pub curves: Curves,

    /// Colour filter and its strength, 0..=100.
    pub tone: ColorTone,
    pub tone_amount: f32,

    /// Local contrast, -100..=100.
    pub clarity: f32,
    /// Unsharp mask: amount in percent, radius in pixels, threshold in 8-bit levels.
    pub sharpen: f32,
    pub sharpen_radius: f32,
    pub sharpen_threshold: f32,
}

impl Default for Stage {
    fn default() -> Self {
        Stage {
            rotate: 0,
            flip_h: false,
            flip_v: false,
            denoise: 0.0,
            denoise_color: 0.0,
            denoise_detail: 50.0,
            black: 0.0,
            white: 1.0,
            gamma: 1.0,
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            temperature: 0.0,
            tint: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
            hue: 0.0,
            curves: Curves::default(),
            tone: ColorTone::None,
            tone_amount: 100.0,
            clarity: 0.0,
            sharpen: 0.0,
            sharpen_radius: 1.0,
            sharpen_threshold: 2.0,
        }
    }
}

impl Stage {
    pub fn has_transform(&self) -> bool {
        !self.rotate.is_multiple_of(4) || self.flip_h || self.flip_v
    }

    fn has_denoise(&self) -> bool {
        self.denoise > 0.0 || self.denoise_color > 0.0
    }

    fn has_tone(&self) -> bool {
        self.black != 0.0
            || self.white != 1.0
            || self.gamma != 1.0
            || self.exposure != 0.0
            || self.contrast != 0.0
            || self.highlights != 0.0
            || self.shadows != 0.0
            || self.temperature != 0.0
            || self.tint != 0.0
            || self.saturation != 0.0
            || self.vibrance != 0.0
            || self.hue != 0.0
            || !self.curves.is_identity()
            || self.has_filter()
    }

    pub fn has_filter(&self) -> bool {
        self.tone != ColorTone::None && self.tone_amount > 0.0
    }

    fn has_pixels(&self) -> bool {
        self.has_denoise() || self.has_tone() || self.clarity != 0.0 || self.sharpen > 0.0
    }

    pub fn is_identity(&self) -> bool {
        !self.has_transform() && !self.has_pixels()
    }

    /// Only the rotation/flip part of this stage.
    pub fn transform_only(&self) -> Stage {
        Stage { rotate: self.rotate, flip_h: self.flip_h, flip_v: self.flip_v, ..Stage::default() }
    }

    /// Output dimensions for an input of `w`×`h`.
    pub fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
        if self.rotate % 2 == 1 { (h, w) } else { (w, h) }
    }

    pub fn apply(&self, img: RgbaImage, scale: f32) -> RgbaImage {
        use image::imageops;
        let mut img = match self.rotate % 4 {
            1 => imageops::rotate90(&img),
            2 => imageops::rotate180(&img),
            3 => imageops::rotate270(&img),
            _ => img,
        };
        if self.flip_h {
            imageops::flip_horizontal_in_place(&mut img);
        }
        if self.flip_v {
            imageops::flip_vertical_in_place(&mut img);
        }
        if !self.has_pixels() {
            return img;
        }

        let mut p = Planes::from_image(&img);
        if self.has_denoise() {
            self.apply_denoise(&mut p, scale);
        }
        if self.has_tone() {
            Tone::new(self).apply(&mut p);
        }
        if self.clarity != 0.0 {
            let sigma = (p.w.max(p.h) as f32 * 0.012).max(2.0);
            let k = self.clarity / 100.0;
            p.add_luma_detail(sigma, |y, d| d * k * 4.0 * y * (1.0 - y));
        }
        if self.sharpen > 0.0 {
            let amount = self.sharpen / 100.0;
            let thr = self.sharpen_threshold / 255.0;
            let sigma = (self.sharpen_radius * scale).max(0.3);
            p.add_luma_detail(sigma, |_, d| {
                // Soft threshold so low-contrast texture (noise) isn't amplified.
                let m = if thr > 0.0 { ((d.abs() - thr * 0.5) / thr).clamp(0.0, 1.0) } else { 1.0 };
                d * m * amount
            });
        }
        p.write(&mut img);
        img
    }

    fn apply_denoise(&self, p: &mut Planes, scale: f32) {
        let (w, h) = (p.w, p.h);
        let mut y = p.luma();
        let mut cb: Vec<f32> = p.b.par_iter().zip(&y).map(|(b, l)| (b - l) * 0.564).collect();
        let mut cr: Vec<f32> = p.r.par_iter().zip(&y).map(|(r, l)| (r - l) * 0.713).collect();

        if self.denoise > 0.0 {
            let filtered = nlm(&y, w, h, self.denoise / 100.0 * 0.12);
            let keep = self.denoise_detail / 100.0 * 0.5;
            y.par_iter_mut().zip(&filtered).for_each(|(v, &f)| *v = f + (*v - f) * keep);
        }
        if self.denoise_color > 0.0 {
            let s = self.denoise_color / 100.0;
            let r = (((1.0 + s * 10.0) * scale).round() as usize).max(1);
            let t = (s * 4.0).min(1.0);
            for c in [&mut cb, &mut cr] {
                let f = guided(&y, c, w, h, r, 0.002);
                c.par_iter_mut().zip(&f).for_each(|(v, &f)| *v += (f - *v) * t);
            }
        }

        p.r.par_iter_mut().zip(p.g.par_iter_mut()).zip(p.b.par_iter_mut()).enumerate().for_each(|(i, ((r, g), b))| {
            *r = y[i] + 1.403 * cr[i];
            *g = y[i] - 0.344 * cb[i] - 0.714 * cr[i];
            *b = y[i] + 1.773 * cb[i];
        });
    }
}

// --- Tone & colour ---------------------------------------------------------------------------

const LUT_N: usize = 4096;

struct Lut(Vec<f32>);

impl Lut {
    fn build(f: impl Fn(f32) -> f32) -> Lut {
        Lut((0..LUT_N).map(|i| f(i as f32 / (LUT_N - 1) as f32)).collect())
    }

    #[inline]
    fn get(&self, x: f32) -> f32 {
        let p = x.clamp(0.0, 1.0) * (LUT_N - 1) as f32;
        let i = p as usize;
        let j = (i + 1).min(LUT_N - 1);
        self.0[i] + (self.0[j] - self.0[i]) * (p - i as f32)
    }
}

fn srgb_to_linear(x: f32) -> f32 {
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(x: f32) -> f32 {
    if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

/// Per-pixel tone/colour operations, mostly folded into lookup tables.
struct Tone {
    /// Levels, exposure, white balance and contrast, per channel.
    base: [Lut; 3],
    /// Shadows/highlights as a function of luma.
    shadows_highlights: Option<Lut>,
    /// Hue rotation matrix, if any.
    hue: Option<[[f32; 3]; 3]>,
    saturation: f32,
    vibrance: f32,
    /// Master curve composed with each channel curve.
    curves: Option<[Lut; 3]>,
    /// Colour filter and its strength, 0..=1.
    filter: Option<(ColorTone, f32)>,
}

impl Tone {
    fn new(s: &Stage) -> Tone {
        let t = s.temperature / 100.0;
        let m = s.tint / 100.0;
        let gains = [(1.0 + 0.25 * t) * (1.0 + 0.1 * m), 1.0 - 0.2 * m, (1.0 - 0.25 * t) * (1.0 + 0.1 * m)];
        let exposure = s.exposure.exp2();
        let k = s.contrast / 100.0;
        let range = (s.white - s.black).max(1e-3);
        let base = std::array::from_fn(|c| {
            Lut::build(|x| {
                let x = ((x - s.black) / range).clamp(0.0, 1.0).powf(1.0 / s.gamma.max(0.01));
                let x = linear_to_srgb(srgb_to_linear(x) * exposure * gains[c]).clamp(0.0, 1.0);
                if k >= 0.0 {
                    x + (x * x * (3.0 - 2.0 * x) - x) * k
                } else {
                    0.5 + (x - 0.5) * (1.0 + k * 0.5)
                }
            })
        });

        let shadows_highlights = (s.shadows != 0.0 || s.highlights != 0.0).then(|| {
            // Bumps peaking in the shadows (1/3) and highlights (2/3); scaled to stay monotonic.
            let sh = s.shadows / 100.0 * if s.shadows > 0.0 { 0.3 } else { 0.14 };
            let hi = s.highlights / 100.0 * if s.highlights > 0.0 { 0.14 } else { 0.3 };
            Lut::build(|l| l + sh * 6.75 * l * (1.0 - l).powi(2) + hi * 6.75 * l * l * (1.0 - l))
        });

        let hue = (s.hue != 0.0).then(|| {
            // Rotate chroma in YIQ space.
            let (sin, cos) = s.hue.to_radians().sin_cos();
            let to = [[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]];
            let from = [[1.0, 0.956, 0.621], [1.0, -0.272, -0.647], [1.0, -1.106, 1.703]];
            let rot = [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]];
            mat_mul(&from, &mat_mul(&rot, &to))
        });

        let curves = (!s.curves.is_identity()).then(|| {
            let master = curve_table(s.curves.get(Channel::Rgb), LUT_N);
            std::array::from_fn(|c| {
                let ch = curve_table(&s.curves.points[c + 1], LUT_N);
                let ch = Lut(ch);
                Lut(master.iter().map(|&v| ch.get(v)).collect())
            })
        });

        Tone {
            base,
            shadows_highlights,
            hue,
            saturation: s.saturation / 100.0,
            vibrance: s.vibrance / 100.0,
            curves,
            filter: s.has_filter().then_some((s.tone, s.tone_amount / 100.0)),
        }
    }

    fn apply(&self, p: &mut Planes) {
        p.r.par_iter_mut().zip(p.g.par_iter_mut()).zip(p.b.par_iter_mut()).for_each(|((r, g), b)| {
            let mut c = [self.base[0].get(*r), self.base[1].get(*g), self.base[2].get(*b)];
            if let Some(lut) = &self.shadows_highlights {
                let l = luma(c);
                let d = lut.get(l) - l;
                c = c.map(|v| v + d);
            }
            if let Some(m) = &self.hue {
                c = [0, 1, 2].map(|i| m[i][0] * c[0] + m[i][1] * c[1] + m[i][2] * c[2]);
            }
            if self.saturation != 0.0 || self.vibrance != 0.0 {
                let l = luma(c);
                let max = c[0].max(c[1]).max(c[2]);
                let min = c[0].min(c[1]).min(c[2]);
                let sat = (max - min).clamp(0.0, 1.0);
                // Vibrance boosts muted colours more than already-saturated ones.
                let f = (1.0 + self.saturation) * (1.0 + self.vibrance * (1.0 - sat));
                c = c.map(|v| l + (v - l) * f);
            }
            if let Some(lut) = &self.curves {
                c = [lut[0].get(c[0]), lut[1].get(c[1]), lut[2].get(c[2])];
            }
            if let Some((tone, amount)) = self.filter {
                let from = c.map(|v| v.clamp(0.0, 1.0));
                let to = tone.map(from);
                c = std::array::from_fn(|i| from[i] + (to[i] - from[i]) * amount);
            }
            [*r, *g, *b] = c.map(|v| v.clamp(0.0, 1.0));
        });
    }
}

fn mat_mul(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[inline]
fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

/// Samples a smooth monotone (Fritsch–Carlson) curve through `points` at `n` evenly spaced x.
pub fn curve_table(points: &[[f32; 2]], n: usize) -> Vec<f32> {
    let mut p = points.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4);
    let k = p.len();
    if k < 2 {
        return vec![p.first().map_or(0.0, |q| q[1]); n];
    }
    let d: Vec<f32> = (0..k - 1).map(|i| (p[i + 1][1] - p[i][1]) / (p[i + 1][0] - p[i][0])).collect();
    let mut m = vec![0f32; k];
    m[0] = d[0];
    m[k - 1] = d[k - 2];
    for i in 1..k - 1 {
        m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { (d[i - 1] + d[i]) / 2.0 };
    }
    for i in 0..k - 1 {
        if d[i] == 0.0 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
    }
    (0..n)
        .map(|j| {
            let x = j as f32 / (n - 1) as f32;
            if x <= p[0][0] {
                return p[0][1];
            }
            if x >= p[k - 1][0] {
                return p[k - 1][1];
            }
            let i = p.partition_point(|q| q[0] <= x).saturating_sub(1).min(k - 2);
            let hgt = p[i + 1][0] - p[i][0];
            let t = (x - p[i][0]) / hgt;
            let (t2, t3) = (t * t, t * t * t);
            let y = (2.0 * t3 - 3.0 * t2 + 1.0) * p[i][1]
                + (t3 - 2.0 * t2 + t) * hgt * m[i]
                + (-2.0 * t3 + 3.0 * t2) * p[i + 1][1]
                + (t3 - t2) * hgt * m[i + 1];
            y.clamp(0.0, 1.0)
        })
        .collect()
}

/// Black and white points that clip about 0.1% of values at each end.
pub fn auto_levels(img: &RgbaImage) -> (f32, f32) {
    let mut hist = [0u64; 256];
    for p in img.pixels().filter(|p| p.0[3] >= 128) {
        for c in &p.0[..3] {
            hist[*c as usize] += 1;
        }
    }
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return (0.0, 1.0);
    }
    let clip = total / 1000;
    let mut acc = 0;
    let lo = hist.iter().position(|&n| { acc += n; acc > clip }).unwrap_or(0);
    acc = 0;
    let hi = 255 - hist.iter().rev().position(|&n| { acc += n; acc > clip }).unwrap_or(0);
    if hi <= lo + 8 {
        return (0.0, 1.0);
    }
    (lo as f32 / 255.0, hi as f32 / 255.0)
}

/// Value histograms for luma, red, green and blue.
pub fn histograms(img: &RgbaImage) -> [[u32; 256]; 4] {
    let mut h = [[0u32; 256]; 4];
    for p in img.pixels() {
        let [r, g, b, _] = p.0;
        h[0][luma([r as f32, g as f32, b as f32]).round().min(255.0) as usize] += 1;
        h[1][r as usize] += 1;
        h[2][g as usize] += 1;
        h[3][b as usize] += 1;
    }
    h
}

// --- Planes & filters ------------------------------------------------------------------------

struct Planes {
    w: usize,
    h: usize,
    r: Vec<f32>,
    g: Vec<f32>,
    b: Vec<f32>,
}

impl Planes {
    fn from_image(img: &RgbaImage) -> Planes {
        let px = img.as_raw().as_chunks::<4>().0;
        let ch = |c: usize| px.par_iter().map(|p| p[c] as f32 / 255.0).collect();
        Planes { w: img.width() as usize, h: img.height() as usize, r: ch(0), g: ch(1), b: ch(2) }
    }

    /// Writes RGB back, keeping the image's alpha.
    fn write(&self, img: &mut RgbaImage) {
        let to8 = |v: f32| (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        img.as_mut().as_chunks_mut::<4>().0.par_iter_mut().enumerate().for_each(|(i, p)| {
            p[0] = to8(self.r[i]);
            p[1] = to8(self.g[i]);
            p[2] = to8(self.b[i]);
        });
    }

    fn luma(&self) -> Vec<f32> {
        self.r.par_iter().zip(&self.g).zip(&self.b).map(|((&r, &g), &b)| luma([r, g, b])).collect()
    }

    /// Adds `f(luma, luma - blurred luma)` to every channel.
    fn add_luma_detail(&mut self, sigma: f32, f: impl Fn(f32, f32) -> f32 + Sync) {
        let y = self.luma();
        let blurred = gaussian(&y, self.w, self.h, sigma);
        self.r.par_iter_mut().zip(self.g.par_iter_mut()).zip(self.b.par_iter_mut()).enumerate().for_each(
            |(i, ((r, g), b))| {
                let d = f(y[i], y[i] - blurred[i]);
                *r += d;
                *g += d;
                *b += d;
            },
        );
    }
}

/// Transposes a `w`×`h` plane into `h`×`w`.
fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    const B: usize = 32;
    let mut dst = vec![0f32; w * h];
    dst.par_chunks_mut(h * B).enumerate().for_each(|(bi, chunk)| {
        let x0 = bi * B;
        let nx = chunk.len() / h;
        for y in 0..h {
            for (j, &v) in src[y * w + x0..y * w + x0 + nx].iter().enumerate() {
                chunk[j * h + y] = v;
            }
        }
    });
    dst
}

/// Applies `row` to every row, then to every column.
fn separable(src: &[f32], w: usize, h: usize, row: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let pass = |src: &[f32], w: usize| {
        let mut out = vec![0f32; src.len()];
        out.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(o, s)| row(s, o));
        out
    };
    let a = pass(src, w);
    let t = pass(&transpose(&a, w, h), h);
    transpose(&t, h, w)
}

/// Mean over a (2r+1)-wide window, clamping at the edges.
fn box_row(s: &[f32], o: &mut [f32], r: usize) {
    let n = s.len() as isize;
    let at = |i: isize| s[i.clamp(0, n - 1) as usize];
    let r = r as isize;
    let mut sum: f32 = (-r..=r).map(at).sum();
    let inv = 1.0 / (2 * r + 1) as f32;
    for x in 0..n {
        o[x as usize] = sum * inv;
        sum += at(x + r + 1) - at(x - r);
    }
}

fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    separable(src, w, h, |s, o| box_row(s, o, r))
}

fn gaussian(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma < 3.0 {
        let r = (sigma * 3.0).ceil() as isize;
        let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
        let sum: f32 = k.iter().sum();
        k.iter_mut().for_each(|v| *v /= sum);
        separable(src, w, h, |s, o| {
            let n = s.len() as isize;
            for x in 0..n {
                o[x as usize] = k.iter().enumerate().map(|(j, kv)| kv * s[(x + j as isize - r).clamp(0, n - 1) as usize]).sum();
            }
        })
    } else {
        // Three box blurs approximate a large Gaussian at constant cost.
        let ideal = (12.0 * sigma * sigma / 3.0 + 1.0).sqrt();
        let mut lo = ideal.floor() as i32;
        if lo % 2 == 0 {
            lo -= 1;
        }
        let m = ((12.0 * sigma * sigma - (3 * lo * lo + 12 * lo + 9) as f32) / (-4 * lo - 4) as f32).round() as i32;
        let radii: Vec<usize> = (0..3).map(|i| (if i < m { lo } else { lo + 2 } as usize - 1) / 2).collect();
        separable(src, w, h, |s, o| {
            let mut tmp = s.to_vec();
            for &r in &radii {
                box_row(&tmp, o, r);
                tmp.copy_from_slice(o);
            }
        })
    }
}

/// Edge-preserving smoothing of `p`, steered by the edges in `guide` (He et al.).
fn guided(guide: &[f32], p: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mi = box_mean(guide, w, h, r);
    let mp = box_mean(p, w, h, r);
    let ii: Vec<f32> = guide.par_iter().map(|v| v * v).collect();
    let ip: Vec<f32> = guide.par_iter().zip(p).map(|(a, b)| a * b).collect();
    let mii = box_mean(&ii, w, h, r);
    let mip = box_mean(&ip, w, h, r);
    let (a, b): (Vec<f32>, Vec<f32>) = (0..p.len())
        .into_par_iter()
        .map(|i| {
            let a = (mip[i] - mi[i] * mp[i]) / (mii[i] - mi[i] * mi[i] + eps);
            (a, mp[i] - a * mi[i])
        })
        .unzip();
    let ma = box_mean(&a, w, h, r);
    let mb = box_mean(&b, w, h, r);
    (0..p.len()).into_par_iter().map(|i| ma[i] * guide[i] + mb[i]).collect()
}

/// Gives `img` the broad colour and brightness of `reference` (same size) while keeping its own
/// fine detail. The correction loosely follows the edges in `img`: enough to avoid halos next to
/// strong edges, not so much that it flattens line art.
pub fn match_colors(img: &mut RgbaImage, reference: &RgbaImage) {
    assert_eq!(img.dimensions(), reference.dimensions());
    let mut p = Planes::from_image(img);
    let target = Planes::from_image(reference);
    let guide = p.luma();
    let r = ((p.w.max(p.h) as f32 * 0.012).round() as usize).max(1);
    let (w, h) = (p.w, p.h);
    for (own, want) in [(&mut p.r, &target.r), (&mut p.g, &target.g), (&mut p.b, &target.b)] {
        let diff: Vec<f32> = want.par_iter().zip(own.par_iter()).map(|(a, b)| a - b).collect();
        let fix = guided(&guide, &diff, w, h, r, 0.04);
        own.par_iter_mut().zip(&fix).for_each(|(v, d)| *v += d);
    }
    p.write(img);
}

/// Non-local means denoising of one plane: each pixel becomes a weighted average of nearby
/// pixels whose surrounding 5×5 patch looks similar. `strength` is the filter parameter h.
fn nlm(y: &[f32], w: usize, h: usize, strength: f32) -> Vec<f32> {
    const PATCH: isize = 2;
    const SEARCH: isize = 4;
    const BAND: usize = 32;
    let inv_h2 = 1.0 / (strength * strength).max(1e-6);
    let area = ((2 * PATCH + 1) * (2 * PATCH + 1)) as f32;
    let (wi, hi) = (w as isize, h as isize);

    let mut num = y.to_vec();
    let mut den = vec![1f32; y.len()];
    let mut hsum = vec![0f32; y.len()];
    let mut weight = vec![0f32; y.len()];

    // Each offset in one half-plane also covers its mirror image.
    let offsets = (0..=SEARCH).flat_map(|dy| (-SEARCH..=SEARCH).map(move |dx| (dx, dy))).filter(|&(dx, dy)| dy > 0 || dx > 0);
    for (dx, dy) in offsets {
        // Squared differences, summed horizontally over the patch width.
        hsum.par_chunks_mut(w).enumerate().for_each(|(yy, row)| {
            let a = &y[yy * w..][..w];
            let b = &y[(yy as isize + dy).clamp(0, hi - 1) as usize * w..][..w];
            let d = |x: isize| {
                let v = a[x.clamp(0, wi - 1) as usize] - b[(x + dx).clamp(0, wi - 1) as usize];
                v * v
            };
            let mut sum: f32 = (-PATCH..=PATCH).map(d).sum();
            for x in 0..wi {
                row[x as usize] = sum;
                sum += d(x + PATCH + 1) - d(x - PATCH);
            }
        });
        // Then vertically, turning patch distances into weights.
        weight.par_chunks_mut(w * BAND).enumerate().for_each(|(bi, out)| {
            let y0 = (bi * BAND) as isize;
            let row = |r: isize| &hsum[r.clamp(0, hi - 1) as usize * w..][..w];
            let mut col = vec![0f32; w];
            for r in y0 - PATCH..=y0 + PATCH {
                col.iter_mut().zip(row(r)).for_each(|(c, v)| *c += v);
            }
            for (k, o) in out.chunks_mut(w).enumerate() {
                let yy = y0 + k as isize;
                o.iter_mut().zip(&col).for_each(|(o, c)| *o = (-c / area * inv_h2).exp());
                let (add, sub) = (row(yy + PATCH + 1), row(yy - PATCH));
                col.iter_mut().zip(add.iter().zip(sub)).for_each(|(c, (a, s))| *c += a - s);
            }
        });
        // Accumulate the neighbour at +offset and, symmetrically, at -offset.
        num.par_chunks_mut(w).zip(den.par_chunks_mut(w)).enumerate().for_each(|(yy, (nr, dr))| {
            let yy = yy as isize;
            let x_range = |shift: isize| (0.max(-shift))..(wi.min(wi - shift));
            if yy + dy < hi {
                let q = ((yy + dy) * wi) as usize;
                let wrow = &weight[(yy * wi) as usize..][..w];
                for x in x_range(dx) {
                    let wt = wrow[x as usize];
                    nr[x as usize] += wt * y[q + (x + dx) as usize];
                    dr[x as usize] += wt;
                }
            }
            if yy - dy >= 0 {
                let q = ((yy - dy) * wi) as usize;
                for x in x_range(-dx) {
                    let src = q + (x - dx) as usize;
                    let wt = weight[src];
                    nr[x as usize] += wt * y[src];
                    dr[x as usize] += wt;
                }
            }
        });
    }
    num.par_iter().zip(&den).map(|(n, d)| n / d).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_image() -> RgbaImage {
        RgbaImage::from_fn(64, 48, |x, y| image::Rgba([(x * 4) as u8, (y * 5) as u8, ((x + y) * 2) as u8, 255]))
    }

    #[test]
    fn identity_is_lossless() {
        let img = test_image();
        assert_eq!(Stage::default().apply(img.clone(), 1.0), img);
        // Tone pass with neutral values round-trips within rounding.
        let s = Stage { saturation: 1e-6, ..Stage::default() };
        let out = s.apply(img.clone(), 1.0);
        let max = out.as_raw().iter().zip(img.as_raw()).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(max <= 1, "max diff {max}");
    }

    #[test]
    fn identity_curve_table() {
        let t = curve_table(&[[0.0, 0.0], [1.0, 1.0]], 11);
        for (i, v) in t.iter().enumerate() {
            assert!((v - i as f32 / 10.0).abs() < 1e-5);
        }
        let t = curve_table(&[[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]], 101);
        assert!(t.windows(2).all(|w| w[1] >= w[0]), "monotone");
        assert!((t[50] - 0.7).abs() < 1e-4);
    }

    #[test]
    fn rotation_changes_size() {
        let s = Stage { rotate: 1, ..Stage::default() };
        let out = s.apply(test_image(), 1.0);
        assert_eq!(out.dimensions(), (48, 64));
        assert_eq!(s.output_size(64, 48), (48, 64));
    }

    #[test]
    fn color_tones() {
        let img = test_image();
        let with = |tone, tone_amount| Stage { tone, tone_amount, ..Stage::default() }.apply(img.clone(), 1.0);
        assert!(with(ColorTone::Monochrome, 100.0).pixels().all(|p| p.0[0] == p.0[1] && p.0[1] == p.0[2]));
        let inverted = with(ColorTone::Inverted, 100.0);
        assert!(inverted.pixels().zip(img.pixels()).all(|(a, b)| (0..3).all(|i| (a.0[i] as i32 + b.0[i] as i32 - 255).abs() <= 1)));
        for tone in ColorTone::ALL {
            assert_eq!(with(tone, 0.0), img, "{tone:?} at zero strength");
            assert_eq!(with(tone, 100.0) == img, tone == ColorTone::None, "{tone:?}");
            // Every channel stays in range, so nothing is clipped flat.
            for v in 0..=20 {
                let c = tone.map([v as f32 / 20.0; 3]);
                assert!(c.iter().all(|v| (-0.001..=1.001).contains(v)), "{tone:?} {c:?}");
            }
        }
    }

    #[test]
    fn styles_replace_each_other_and_keep_corrections() {
        let mine = Stage { rotate: 1, denoise: 30.0, black: 0.1, saturation: 50.0, ..Stage::default() };
        let base = Style::Original.applied_to(&mine);
        assert_eq!(base, Stage { saturation: 0.0, ..mine.clone() });
        for style in Style::ALL {
            let styled = style.applied_to(&mine);
            assert_eq!(styled == base, style == Style::Original, "{style:?}");
            assert_eq!(Style::Original.applied_to(&styled), base, "{style:?}");
            assert_eq!(style.applied_to(&Style::Noir.applied_to(&mine)), styled, "{style:?}");
        }
    }

    #[test]
    fn filters_keep_flat_images_flat() {
        let flat = vec![0.4f32; 40 * 30];
        for v in nlm(&flat, 40, 30, 0.05).iter().chain(&gaussian(&flat, 40, 30, 5.0)).chain(&gaussian(&flat, 40, 30, 1.0)) {
            assert!((v - 0.4).abs() < 1e-4);
        }
        let g = guided(&flat, &flat, 40, 30, 3, 0.002);
        assert!(g.iter().all(|v| (v - 0.4).abs() < 1e-4));
    }

    #[test]
    fn match_colors_restores_a_shift() {
        let want = test_image();
        let mut img = want.clone();
        img.pixels_mut().for_each(|p| p.0[0] = p.0[0].saturating_add(60));
        let err = |a: &RgbaImage| a.pixels().zip(want.pixels()).map(|(a, b)| a.0[0].abs_diff(b.0[0]) as u64).sum::<u64>();
        let before = err(&img);
        match_colors(&mut img, &want);
        assert!(err(&img) * 4 < before, "{} vs {before}", err(&img));
    }

    #[test]
    fn denoise_reduces_noise() {
        let mut seed = 1u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) as f32 / 65536.0 - 0.5
        };
        let noisy: Vec<f32> = (0..64 * 64).map(|_| 0.5 + rnd() * 0.1).collect();
        let out = nlm(&noisy, 64, 64, 0.06);
        let var = |v: &[f32]| v.iter().map(|x| (x - 0.5).powi(2)).sum::<f32>() / v.len() as f32;
        assert!(var(&out) < var(&noisy) * 0.5);
    }
}
