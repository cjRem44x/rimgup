//! Encoders for upscaled animations.
//!
//! GIF is limited to 256 colours, which is where most of the visible quality loss happens, so the
//! GIF path uses one palette for the whole animation (no colour flicker between frames),
//! error-diffusion dithering (no banding), and temporal stabilisation: pixels that did not
//! visibly change keep the previous frame's palette entry, so dither noise does not crawl in
//! static areas and unchanged regions compress away.

use std::borrow::Cow;
use std::io::Write;

use anyhow::{Result, anyhow};
use color_quant::NeuQuant;
use image::RgbaImage;
use rayon::prelude::*;

/// Index reserved for "unchanged / transparent" in delta frames.
const CLEAR: u8 = 255;
/// Colours (sum of channel differences) within this distance count as unchanged.
const STILL_THRESHOLD: i32 = 18;
/// Slightly damped error diffusion keeps grain down without reintroducing banding.
const DITHER_STRENGTH: f32 = 0.85;

pub struct AnimFrame {
    pub image: RgbaImage,
    pub delay_ms: u32,
}

/// Maps colours to palette indices through a 6-bit-per-channel lookup table.
struct Palette {
    rgb: Vec<[u8; 3]>,
    lut: Vec<u8>,
}

impl Palette {
    fn build(frames: &[AnimFrame], colors: usize) -> Palette {
        // Sample at most ~1M opaque pixels spread across all frames.
        let total: usize = frames.iter().map(|f| f.image.as_raw().len() / 4).sum();
        let step = (total / 1_000_000).max(1);
        let mut samples = Vec::with_capacity(total / step * 4 + 4);
        let mut i = 0usize;
        for f in frames {
            for px in f.image.as_raw().as_chunks::<4>().0 {
                if i.is_multiple_of(step) && px[3] >= 128 {
                    samples.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                i += 1;
            }
        }
        if samples.is_empty() {
            samples.extend_from_slice(&[0, 0, 0, 255]);
        }
        let nq = NeuQuant::new(3, colors, &samples);
        let rgb: Vec<[u8; 3]> = nq.color_map_rgb().as_chunks::<3>().0.to_vec();

        let lut = (0..1usize << 18)
            .into_par_iter()
            .map(|key| {
                let c = [((key >> 12) & 63) << 2 | 2, ((key >> 6) & 63) << 2 | 2, (key & 63) << 2 | 2];
                nearest(&rgb, [c[0] as i32, c[1] as i32, c[2] as i32])
            })
            .collect();
        Palette { rgb, lut }
    }

    fn index(&self, r: i32, g: i32, b: i32) -> u8 {
        let q = |v: i32| (v.clamp(0, 255) as usize) >> 2;
        self.lut[q(r) << 12 | q(g) << 6 | q(b)]
    }
}

fn nearest(rgb: &[[u8; 3]], c: [i32; 3]) -> u8 {
    let mut best = (i32::MAX, 0u8);
    for (i, p) in rgb.iter().enumerate() {
        // Weighted distance roughly following perceived brightness.
        let (dr, dg, db) = (p[0] as i32 - c[0], p[1] as i32 - c[1], p[2] as i32 - c[2]);
        let d = 3 * dr * dr + 4 * dg * dg + 2 * db * db;
        if d < best.0 {
            best = (d, i as u8);
        }
    }
    best.1
}

/// Floyd–Steinberg (serpentine) dithering of one frame onto the palette.
/// Transparent pixels (alpha < 128) become `CLEAR`.
fn dither(img: &RgbaImage, pal: &Palette) -> Vec<u8> {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src = img.as_raw();
    let mut out = vec![0u8; w * h];
    let mut err_cur = vec![[0f32; 3]; w + 2];
    let mut err_next = vec![[0f32; 3]; w + 2];
    for y in 0..h {
        let ltr = y % 2 == 0;
        for step in 0..w {
            let x = if ltr { step } else { w - 1 - step };
            let p = &src[(y * w + x) * 4..][..4];
            if p[3] < 128 {
                out[y * w + x] = CLEAR;
                continue;
            }
            let e = err_cur[x + 1];
            let want = [p[0] as f32 + e[0], p[1] as f32 + e[1], p[2] as f32 + e[2]];
            let idx = pal.index(want[0] as i32, want[1] as i32, want[2] as i32);
            out[y * w + x] = idx;
            let got = pal.rgb[idx as usize];
            let d = [0, 1, 2].map(|c| (want[c] - got[c] as f32).clamp(-64.0, 64.0) * DITHER_STRENGTH);
            let (fwd, back) = if ltr { (x + 2, x) } else { (x, x + 2) };
            for c in 0..3 {
                err_cur[fwd][c] += d[c] * 7.0 / 16.0;
                err_next[back][c] += d[c] * 3.0 / 16.0;
                err_next[x + 1][c] += d[c] * 5.0 / 16.0;
                err_next[fwd][c] += d[c] / 16.0;
            }
        }
        std::mem::swap(&mut err_cur, &mut err_next);
        err_next.iter_mut().for_each(|e| *e = [0.0; 3]);
    }
    out
}

pub fn encode_gif(w: impl Write, frames: &[AnimFrame], progress: &(dyn Fn(f32) + Sync)) -> Result<()> {
    let first = frames.first().ok_or_else(|| anyhow!("no frames"))?;
    let (width, height) = first.image.dimensions();
    let (gw, gh) = (u16::try_from(width)?, u16::try_from(height)?);
    let transparent = frames.iter().any(|f| f.image.pixels().any(|p| p.0[3] < 128));

    let pal = Palette::build(frames, 255);
    progress(0.1);

    let done = std::sync::atomic::AtomicUsize::new(0);
    let mut indexed: Vec<Vec<u8>> = frames
        .par_iter()
        .map(|f| {
            let d = dither(&f.image, &pal);
            let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            progress(0.1 + 0.6 * n as f32 / frames.len() as f32);
            d
        })
        .collect();

    // Temporal stabilisation + delta frames. Only possible without source transparency, since a
    // delta frame cannot turn a pixel back to transparent.
    let mut rects = vec![(0usize, 0usize, width as usize, height as usize); frames.len()];
    if !transparent {
        let n = width as usize * height as usize;
        let mut shown_src: Vec<u8> = first.image.as_raw().clone();
        let mut shown_idx: Vec<u8> = indexed[0].clone();
        for k in 1..frames.len() {
            let src = frames[k].image.as_raw();
            let idx = &mut indexed[k];
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
            for i in 0..n {
                let (a, b) = (&src[i * 4..i * 4 + 3], &shown_src[i * 4..i * 4 + 3]);
                let diff: i32 = (0..3).map(|c| (a[c] as i32 - b[c] as i32).abs()).sum();
                if diff <= STILL_THRESHOLD || idx[i] == shown_idx[i] {
                    idx[i] = CLEAR;
                } else {
                    shown_idx[i] = idx[i];
                    shown_src[i * 4..i * 4 + 3].copy_from_slice(a);
                    let (x, y) = (i % width as usize, i / width as usize);
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
            rects[k] = if x0 == usize::MAX { (0, 0, 1, 1) } else { (x0, y0, x1 - x0 + 1, y1 - y0 + 1) };
        }
    }

    let mut palette_bytes: Vec<u8> = pal.rgb.iter().flatten().copied().collect();
    palette_bytes.resize(256 * 3, 0);

    let encoded: Vec<gif::Frame<'static>> = indexed
        .into_par_iter()
        .zip(rects.into_par_iter())
        .zip(frames.par_iter())
        .map(|((idx, (x, y, rw, rh)), f)| {
            let buffer: Vec<u8> = if (rw, rh) == (width as usize, height as usize) {
                idx
            } else {
                (y..y + rh).flat_map(|row| idx[row * width as usize + x..][..rw].iter().copied()).collect()
            };
            let mut frame = gif::Frame {
                left: x as u16,
                top: y as u16,
                width: rw as u16,
                height: rh as u16,
                buffer: Cow::Owned(buffer),
                transparent: Some(CLEAR),
                delay: (f.delay_ms / 10).min(u16::MAX as u32) as u16,
                dispose: if transparent { gif::DisposalMethod::Background } else { gif::DisposalMethod::Keep },
                ..Default::default()
            };
            frame.make_lzw_pre_encoded();
            frame
        })
        .collect();
    progress(0.95);

    let mut enc = gif::Encoder::new(w, gw, gh, &palette_bytes)?;
    enc.set_repeat(gif::Repeat::Infinite)?;
    for f in &encoded {
        enc.write_lzw_pre_encoded_frame(f)?;
    }
    Ok(())
}

pub fn encode_webp(mut w: impl Write, frames: &[AnimFrame], quality: f32) -> Result<()> {
    use webp_animation::{Encoder, EncoderOptions, EncodingConfig};
    let first = frames.first().ok_or_else(|| anyhow!("no frames"))?;
    let options = EncoderOptions {
        allow_mixed: true,
        encoding_config: Some(EncodingConfig::new_lossy(quality)),
        ..Default::default()
    };
    let mut enc = Encoder::new_with_options(first.image.dimensions(), options).map_err(|e| anyhow!("{e:?}"))?;
    let mut t = 0i32;
    for f in frames {
        enc.add_frame(f.image.as_raw(), t).map_err(|e| anyhow!("{e:?}"))?;
        // Match browsers, which play tiny GIF delays at 100ms.
        t += if f.delay_ms < 20 { 100 } else { f.delay_ms as i32 };
    }
    let data = enc.finalize(t).map_err(|e| anyhow!("{e:?}"))?;
    w.write_all(&data)?;
    Ok(())
}
