//! Batch processing: prepares inputs for the engine, runs it, and writes final outputs.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use image::codecs::gif::GifDecoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::imageops::FilterType;
use image::{AnimationDecoder, DynamicImage, ImageFormat, ImageReader, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::adjust::{Edits, Stage};
use crate::animenc::{self, AnimFrame};
use crate::engine::{Engine, Model, RunOptions};
use crate::redraw::{self, Flux};

/// Still images are sent to the engine in groups so the model is loaded once per group.
const CHUNK: usize = 24;

/// Share of the progress bar the redraw step takes.
const REDRAW_SHARE: f32 = 0.65;

pub const IMAGE_EXTS: &[&str] = &["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff", "tga", "qoi"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutFormat {
    Auto,
    Png,
    Jpeg,
    Webp,
}

impl OutFormat {
    pub const ALL: [OutFormat; 4] = [OutFormat::Auto, OutFormat::Png, OutFormat::Jpeg, OutFormat::Webp];

    pub fn label(self) -> &'static str {
        match self {
            OutFormat::Auto => "Same as source",
            OutFormat::Png => "PNG",
            OutFormat::Jpeg => "JPEG",
            OutFormat::Webp => "WebP (lossless)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnimFormat {
    Gif,
    Webp,
}

impl AnimFormat {
    pub const ALL: [AnimFormat; 2] = [AnimFormat::Gif, AnimFormat::Webp];

    pub fn label(self) -> &'static str {
        match self {
            AnimFormat::Gif => "GIF",
            AnimFormat::Webp => "Animated WebP (full colour)",
        }
    }
}

/// Light blur applied to GIF frames before upscaling. GIFs are usually dithered, and models
/// otherwise "enhance" the dither pattern into a crosshatch texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Smoothing {
    Off,
    Light,
    Strong,
}

impl Smoothing {
    pub const ALL: [Smoothing; 3] = [Smoothing::Off, Smoothing::Light, Smoothing::Strong];

    pub fn label(self) -> &'static str {
        match self {
            Smoothing::Off => "Off",
            Smoothing::Light => "Light",
            Smoothing::Strong => "Strong",
        }
    }

    pub fn sigma(self) -> Option<f32> {
        match self {
            Smoothing::Off => None,
            Smoothing::Light => Some(0.6),
            Smoothing::Strong => Some(1.0),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Model for still images.
    pub model: Model,
    /// Model for animated GIFs.
    pub gif_model: Model,
    pub gif_smoothing: Smoothing,
    pub anim_format: AnimFormat,
    pub scale: u32,
    pub format: OutFormat,
    pub jpeg_quality: u8,
    pub webp_quality: u8,
    /// `None` writes next to each source file.
    pub out_dir: Option<PathBuf>,
    pub gpu: Option<u32>,
    pub tile: u32,
    pub tta: bool,
    pub skip_existing: bool,
    /// Generative redraw of stills before upscaling. Never saved to disk.
    #[serde(skip)]
    pub redraw: redraw::Options,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            model: Model::Photo,
            gif_model: Model::Anime,
            gif_smoothing: Smoothing::Light,
            anim_format: AnimFormat::Gif,
            scale: 4,
            format: OutFormat::Auto,
            jpeg_quality: 92,
            webp_quality: 90,
            out_dir: None,
            gpu: None,
            tile: 0,
            tta: false,
            skip_existing: true,
            redraw: redraw::Options::default(),
        }
    }
}

impl Settings {
    fn run_options(&self, model: Model) -> RunOptions {
        RunOptions { model, scale: self.scale, gpu: self.gpu, tile: self.tile, tta: self.tta }
    }
}

/// What to do to an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The whole chain: edits before AI, optional redraw, upscale, edits after AI.
    Upscale,
    /// Edits before AI and a redraw, without upscaling.
    Redraw,
    /// Only the edits, at the original size.
    Adjust,
    /// The working image as it is.
    Keep,
}

/// Largest result kept in memory as a working image, in pixels (4 bytes each).
const MAX_APPLY: u64 = 100_000_000;

#[derive(Debug)]
pub enum Event {
    /// The result of a work item with `apply` set.
    Applied(Arc<RgbaImage>),
    /// Item is being processed; fraction in 0..=1.
    Progress(usize, f32),
    Done { id: usize, output: PathBuf, size: (u32, u32), secs: f32 },
    Skipped { id: usize, output: PathBuf },
    Failed(usize, String),
    Finished { cancelled: bool },
}

/// Opens an image by its contents rather than its extension, since downloaded files are often
/// misnamed (e.g. a WebP or PNG saved as `.jpg`).
pub fn open_image(path: &Path) -> Result<DynamicImage> {
    Ok(ImageReader::open(path)?.with_guessed_format()?.decode()?)
}

/// The real format and dimensions of an image file.
fn probe(path: &Path) -> Result<(Option<ImageFormat>, (u32, u32))> {
    let reader = ImageReader::open(path)?.with_guessed_format()?;
    let format = reader.format();
    Ok((format, reader.into_dimensions()?))
}

pub fn is_gif(path: &Path) -> bool {
    ext_of(path) == "gif"
}

fn ext_of(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

pub fn output_path(input: &Path, s: &Settings, step: Step) -> PathBuf {
    let ext = if is_gif(input) {
        match s.anim_format {
            AnimFormat::Gif => "gif",
            AnimFormat::Webp => "webp",
        }
    } else {
        match s.format {
            OutFormat::Png => "png",
            OutFormat::Jpeg => "jpg",
            OutFormat::Webp => "webp",
            OutFormat::Auto => match ext_of(input).as_str() {
                "jpg" | "jpeg" => "jpg",
                "webp" => "webp",
                _ => "png",
            },
        }
    };
    let stem = input.file_stem().unwrap_or_default().to_string_lossy();
    let dir = s
        .out_dir
        .clone()
        .unwrap_or_else(|| input.parent().map(Path::to_path_buf).unwrap_or_default());
    let tag = match step {
        Step::Redraw => s.redraw.tag(),
        Step::Adjust => "_adjusted".into(),
        Step::Keep => String::new(),
        Step::Upscale if is_gif(input) => format!("_x{}", s.scale),
        Step::Upscale => format!("{}_x{}", s.redraw.suffix(), s.scale),
    };
    dir.join(format!("{stem}{tag}.{ext}"))
}

/// Removes work folders left behind by rimgup processes that are no longer running.
pub fn cleanup_stale_workdirs() {
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else { return };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(pid) = name.strip_prefix("rimgup-").and_then(|r| r.split('-').next()).and_then(|p| p.parse::<u32>().ok())
        else {
            continue;
        };
        if pid != std::process::id() && !Path::new(&format!("/proc/{pid}")).exists() {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

struct WorkDir(PathBuf);

impl WorkDir {
    fn new() -> Result<Self> {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rimgup-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("in"))?;
        std::fs::create_dir_all(dir.join("out"))?;
        Ok(WorkDir(dir))
    }
    fn input(&self) -> PathBuf {
        self.0.join("in")
    }
    fn output(&self) -> PathBuf {
        self.0.join("out")
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One file to process.
#[derive(Clone)]
pub struct WorkItem {
    pub id: usize,
    pub path: PathBuf,
    pub edits: Arc<Edits>,
    /// Replace an existing output even when `skip_existing` is set (e.g. after re-editing).
    pub overwrite: bool,
    /// Write here instead of the default output path; the extension picks the format.
    pub output: Option<PathBuf>,
    /// An already approved redraw of this image, used instead of running the model again.
    pub redrawn: Option<Arc<RgbaImage>>,
    /// The working image to use in place of the file, when steps were already applied to it.
    pub source: Option<Arc<RgbaImage>>,
    pub step: Step,
    /// Redraw as part of [`Step::Upscale`].
    pub redraw: bool,
    /// Hand the result back as [`Event::Applied`] instead of writing a file.
    pub apply: bool,
}

/// Loads the working image, or the file when nothing was applied to it.
fn load(path: &Path, source: &Option<Arc<RgbaImage>>) -> Result<RgbaImage> {
    match source {
        Some(img) => Ok((**img).clone()),
        None => Ok(open_image(path).context("reading image")?.into_rgba8()),
    }
}

struct Task {
    id: usize,
    path: PathBuf,
    out: PathBuf,
    edits: Arc<Edits>,
    redrawn: Option<Arc<RgbaImage>>,
    source: Option<Arc<RgbaImage>>,
}

/// Processes `items` and reports through `emit`. Blocks until done.
pub fn run(engine: &Engine, items: Vec<WorkItem>, settings: &Settings, cancel: &AtomicBool, emit: &(dyn Fn(Event) + Sync)) {
    let mut stills = Vec::new();
    let mut to_redraw = Vec::new();
    let mut gifs = Vec::new();
    let mut singles = Vec::new();
    for item in items {
        let out = item.output.clone().unwrap_or_else(|| output_path(&item.path, settings, item.step));
        if item.apply {
            singles.push((item, out));
            continue;
        }
        let WorkItem { id, path, edits, overwrite, redrawn, source, step, redraw, .. } = item.clone();
        if settings.skip_existing && !overwrite && out.exists() {
            emit(Event::Skipped { id, output: out });
        } else if is_gif(&path) {
            gifs.push((Task { id, path, out, edits, redrawn: None, source: None }, step));
        } else if step != Step::Upscale {
            singles.push((item, out));
        } else if redraw {
            to_redraw.push(Task { id, path, out, edits, redrawn, source });
        } else {
            stills.push(Task { id, path, out, edits, redrawn, source });
        }
    }

    for (item, out) in &singles {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let start = Instant::now();
        let id = item.id;
        emit(Event::Progress(id, 0.0));
        let res = render(engine, item, settings, cancel, |p| emit(Event::Progress(id, p * 0.95))).and_then(|img| {
            let size = img.dimensions();
            if item.apply {
                return Ok(Event::Applied(Arc::new(img)));
            }
            save_still(&DynamicImage::ImageRgba8(img), out, settings)?;
            Ok(Event::Done { id, output: out.clone(), size, secs: start.elapsed().as_secs_f32() })
        });
        emit(res.unwrap_or_else(|e| Event::Failed(id, format!("{e:#}"))));
    }

    // Redraws take a while, so finish those images in small groups.
    let chunks = to_redraw.chunks(4).map(|c| (c, true)).chain(stills.chunks(CHUNK).map(|c| (c, false)));
    for (chunk, redrawing) in chunks {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if let Err(e) = run_stills(engine, chunk, redrawing, settings, cancel, emit) {
            for t in chunk {
                emit(Event::Failed(t.id, format!("{e:#}")));
            }
        }
    }

    for (t, step) in &gifs {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let start = Instant::now();
        match run_gif(engine, t, *step, settings, cancel, emit) {
            Ok(size) => emit(Event::Done { id: t.id, output: t.out.clone(), size, secs: start.elapsed().as_secs_f32() }),
            Err(e) => emit(Event::Failed(t.id, format!("{e:#}"))),
        }
    }

    emit(Event::Finished { cancelled: cancel.load(Ordering::Relaxed) });
}

fn run_stills(
    engine: &Engine,
    chunk: &[Task],
    redrawing: bool,
    settings: &Settings,
    cancel: &AtomicBool,
    emit: &(dyn Fn(Event) + Sync),
) -> Result<()> {
    let start = Instant::now();
    let work = WorkDir::new()?;

    // Stage inputs under index names. The engine reads jpg/png/webp itself (named by their real
    // format, not their extension); anything else, or anything with pre-upscale edits, is
    // converted to PNG first.
    let staged: Vec<Option<(u32, u32)>> = if redrawing {
        stage_redrawn(engine, chunk, settings, &work, cancel, emit)?
    } else {
        chunk
        .par_iter()
        .enumerate()
        .map(|(k, task)| {
            let Task { id, path, edits, .. } = task;
            let res = (|| -> Result<(u32, u32)> {
                if task.source.is_some() || !edits.pre.is_identity() {
                    return stage_png(task, &work.input(), k);
                }
                let (format, dims) = probe(path).context("reading image")?;
                match format {
                    Some(ImageFormat::Jpeg) => link_or_copy(path, &work.input().join(format!("{k:05}.jpg")))?,
                    Some(ImageFormat::Png) => link_or_copy(path, &work.input().join(format!("{k:05}.png")))?,
                    Some(ImageFormat::WebP) => link_or_copy(path, &work.input().join(format!("{k:05}.webp")))?,
                    _ => {
                        stage_png(task, &work.input(), k)?;
                    }
                }
                Ok(dims)
            })();
            match res {
                Ok(d) => Some(d),
                Err(e) => {
                    emit(Event::Failed(*id, format!("{e:#}")));
                    None
                }
            }
        })
        .collect()
    };

    // Redrawing is most of the work when it is on.
    let base = if redrawing { REDRAW_SHARE } else { 0.0 };
    let count = staged.iter().flatten().count();
    if count == 0 {
        return Ok(());
    }
    for (t, dims) in chunk.iter().zip(&staged) {
        if dims.is_some() {
            emit(Event::Progress(t.id, base));
        }
    }

    let opts = settings.run_options(settings.model);
    let mut log = engine.run_dir(&work.input(), &work.output(), &opts, cancel, |done| {
        let frac = base + done as f32 / count as f32 * (0.9 - base);
        for (t, dims) in chunk.iter().zip(&staged) {
            if dims.is_some() {
                emit(Event::Progress(t.id, frac));
            }
        }
    })?;

    // The engine's own decoder rejects some files our decoder accepts (unusual JPEG/PNG/WebP
    // variants). Retry those once as plain RGBA PNGs.
    let missing: Vec<usize> = (0..chunk.len())
        .filter(|&k| staged[k].is_some() && !work.output().join(format!("{k:05}.png")).exists())
        .collect();
    if !missing.is_empty() && !redrawing {
        let retry = WorkDir::new()?;
        let ok: Vec<usize> = missing.par_iter().copied().filter(|&k| stage_png(&chunk[k], &retry.input(), k).is_ok()).collect();
        if !ok.is_empty() {
            log = engine.run_dir(&retry.input(), &retry.output(), &opts, cancel, |_| {})?;
            for k in ok {
                let name = format!("{k:05}.png");
                let _ = std::fs::rename(retry.output().join(&name), work.output().join(&name));
            }
        }
    }
    let engine_error = crate::engine::error_lines(&log);

    let per_item = start.elapsed().as_secs_f32() / count as f32;
    chunk.par_iter().zip(&staged).enumerate().for_each(|(k, (Task { id, out, edits, .. }, dims))| {
        let Some((w, h)) = *dims else { return };
        let up = work.output().join(format!("{k:05}.png"));
        let res = (|| -> Result<(u32, u32)> {
            if !up.exists() {
                if engine_error.is_empty() {
                    bail!("the upscaler produced no output for this image");
                }
                bail!("the upscaler failed: {engine_error}");
            }
            let img = image::open(&up)?;
            let img = fit(img, w * settings.scale, h * settings.scale);
            let img = if edits.post.is_identity() {
                img
            } else {
                DynamicImage::ImageRgba8(edits.post.apply(img.into_rgba8(), 1.0))
            };
            let size = (img.width(), img.height());
            save_still(&img, out, settings)?;
            Ok(size)
        })();
        match res {
            Ok(size) => emit(Event::Done { id: *id, output: out.clone(), size, secs: per_item }),
            Err(e) => emit(Event::Failed(*id, format!("{e:#}"))),
        }
    });
    Ok(())
}

/// Redraws each image in turn (one at a time, to stay within VRAM) and stages the results. Returns
/// the sizes the images had before, which the final output size is based on.
fn stage_redrawn(
    engine: &Engine,
    chunk: &[Task],
    settings: &Settings,
    work: &WorkDir,
    cancel: &AtomicBool,
    emit: &(dyn Fn(Event) + Sync),
) -> Result<Vec<Option<(u32, u32)>>> {
    let flux = Flux::locate().context("the redraw model is not installed")?;
    let device = flux.device_for(engine, settings.gpu)?;
    let mut staged = Vec::with_capacity(chunk.len());
    for (k, t) in chunk.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        emit(Event::Progress(t.id, 0.0));
        let res = (|| -> Result<(u32, u32)> {
            let img = t.edits.pre.apply(load(&t.path, &t.source)?, 1.0);
            let out = work.input().join(format!("{k:05}.png"));
            match &t.redrawn {
                Some(r) => r.save(out)?,
                None => flux
                    .redraw(&img, &settings.redraw, device.as_deref(), &work.0, cancel, |p| emit(Event::Progress(t.id, p * REDRAW_SHARE)))?
                    .save(out)?,
            }
            Ok(img.dimensions())
        })();
        match res {
            Ok(dims) => staged.push(Some(dims)),
            Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
            Err(e) => {
                emit(Event::Failed(t.id, format!("{e:#}")));
                staged.push(None);
            }
        }
    }
    Ok(staged)
}

/// Runs one step on a still and returns the result.
fn render(engine: &Engine, item: &WorkItem, settings: &Settings, cancel: &AtomicBool, progress: impl Fn(f32)) -> Result<RgbaImage> {
    let edits = &item.edits;
    let redraw = |img: RgbaImage, progress: &dyn Fn(f32)| match &item.redrawn {
        Some(r) => Ok((**r).clone()),
        None => redraw_image(engine, &img, &settings.redraw, settings.gpu, cancel, progress),
    };
    let img = load(&item.path, &item.source)?;
    let img = if item.step == Step::Keep { img } else { edits.pre.apply(img, 1.0) };
    match item.step {
        Step::Keep => Ok(img),
        Step::Adjust => Ok(edits.post.apply(img, 1.0)),
        Step::Redraw => redraw(img, &progress),
        Step::Upscale => {
            let (w, h) = (img.width() * settings.scale, img.height() * settings.scale);
            let pixels = w as u64 * h as u64;
            if item.apply && pixels > MAX_APPLY {
                bail!("{w}×{h} is too large to keep working on ({} MP); use Export instead", pixels / 1_000_000);
            }
            let img = if item.redraw { redraw(img, &|p| progress(p * REDRAW_SHARE))? } else { img };
            let up = upscale_to(engine, &img, (w, h), settings.model, settings, None, cancel)?;
            Ok(edits.post.apply(up, 1.0))
        }
    }
}

/// Redraws one file (or its working image) with its pre-upscale edits, exactly as a full run would.
#[allow(clippy::too_many_arguments)]
pub fn redraw_file(
    engine: &Engine,
    path: &Path,
    source: &Option<Arc<RgbaImage>>,
    pre: &Stage,
    opts: &redraw::Options,
    gpu: Option<u32>,
    cancel: &AtomicBool,
    progress: impl Fn(f32),
) -> Result<RgbaImage> {
    redraw_image(engine, &pre.apply(load(path, source)?, 1.0), opts, gpu, cancel, progress)
}

/// Creates images one after another, passing each to `done` as soon as it is ready. The model is
/// unloaded after every image. `progress` receives 0..=1 over all of them.
pub fn generate(
    engine: &Engine,
    specs: Vec<redraw::Generate>,
    gpu: Option<u32>,
    cancel: &AtomicBool,
    progress: impl Fn(f32),
    mut done: impl FnMut(redraw::Generate, RgbaImage) -> Result<()>,
) -> Result<()> {
    let flux = Flux::locate().context("the image model is not installed")?;
    let device = flux.device_for(engine, gpu)?;
    let work = WorkDir::new()?;
    let n = specs.len() as f32;
    for (i, spec) in specs.into_iter().enumerate() {
        let img = flux.generate(&spec, device.as_deref(), &work.0, cancel, |p| progress((i as f32 + p) / n))?;
        done(spec, img)?;
    }
    Ok(())
}

/// Saves a finished image, choosing the format by extension.
pub fn save(img: RgbaImage, out: &Path, settings: &Settings) -> Result<()> {
    save_still(&DynamicImage::ImageRgba8(img), out, settings)
}

fn redraw_image(
    engine: &Engine,
    img: &RgbaImage,
    opts: &redraw::Options,
    gpu: Option<u32>,
    cancel: &AtomicBool,
    progress: impl Fn(f32),
) -> Result<RgbaImage> {
    let flux = Flux::locate().context("the redraw model is not installed")?;
    let device = flux.device_for(engine, gpu)?;
    let work = WorkDir::new()?;
    flux.redraw(img, opts, device.as_deref(), &work.0, cancel, progress)
}

/// Resamples to the requested size when the model's native scale differs.
fn fit(img: DynamicImage, w: u32, h: u32) -> DynamicImage {
    if img.width() == w && img.height() == h {
        img
    } else {
        img.resize_exact(w, h, FilterType::Lanczos3)
    }
}

/// Decodes any supported image, applies the pre-upscale edits and writes it as an 8-bit RGBA PNG
/// the engine can read. Returns the staged size.
fn stage_png(task: &Task, dir: &Path, k: usize) -> Result<(u32, u32)> {
    let img = task.edits.pre.apply(load(&task.path, &task.source)?, 1.0);
    img.save(dir.join(format!("{k:05}.png")))?;
    Ok(img.dimensions())
}

/// Upscales one in-memory image (for live previews) and returns it at `scale`× size. The work
/// folder is removed before returning.
pub fn upscale_image(
    engine: &Engine,
    img: &RgbaImage,
    model: Model,
    settings: &Settings,
    smoothing: Option<f32>,
    cancel: &AtomicBool,
) -> Result<RgbaImage> {
    let size = (img.width() * settings.scale, img.height() * settings.scale);
    upscale_to(engine, img, size, model, settings, smoothing, cancel)
}

fn upscale_to(
    engine: &Engine,
    img: &RgbaImage,
    size: (u32, u32),
    model: Model,
    settings: &Settings,
    smoothing: Option<f32>,
    cancel: &AtomicBool,
) -> Result<RgbaImage> {
    let work = WorkDir::new()?;
    match smoothing {
        Some(s) => image::imageops::blur(img, s).save(work.input().join("0.png"))?,
        None => img.save(work.input().join("0.png"))?,
    }
    let log = engine.run_dir(&work.input(), &work.output(), &settings.run_options(model), cancel, |_| {})?;
    let up = work.output().join("0.png");
    if !up.exists() {
        bail!("the upscaler failed: {}", crate::engine::error_lines(&log));
    }
    Ok(fit(image::open(up)?, size.0, size.1).into_rgba8())
}

fn link_or_copy(src: &Path, dst: &Path) -> Result<()> {
    // The engine skips symlinks when reading a directory, so hard-link (or copy across filesystems).
    if std::fs::hard_link(src, dst).is_err() {
        std::fs::copy(src, dst)?;
    }
    Ok(())
}

/// Writes to a temporary sibling first so a crash never leaves a truncated output behind.
fn write_atomic(out: &Path, write: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = out.with_file_name(format!(".{}.part", out.file_name().unwrap_or_default().to_string_lossy()));
    let res = (|| {
        let mut w = BufWriter::new(File::create(&tmp)?);
        write(&mut w)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, out)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

fn save_still(img: &DynamicImage, out: &Path, s: &Settings) -> Result<()> {
    write_atomic(out, |w| {
        match ext_of(out).as_str() {
            "jpg" | "jpeg" => {
                let rgb = img.to_rgb8();
                JpegEncoder::new_with_quality(w, s.jpeg_quality).encode_image(&rgb)?;
            }
            "webp" => {
                let rgba = img.to_rgba8();
                DynamicImage::ImageRgba8(rgba).write_with_encoder(WebPEncoder::new_lossless(w))?;
            }
            _ => img.write_with_encoder(PngEncoder::new(w))?,
        }
        Ok(())
    })
}

/// Upscales a GIF, or only edits its frames for [`Step::Adjust`].
fn run_gif(engine: &Engine, task: &Task, step: Step, settings: &Settings, cancel: &AtomicBool, emit: &(dyn Fn(Event) + Sync)) -> Result<(u32, u32)> {
    let Task { id, path, out, edits, .. } = task;
    let id = *id;
    let upscale = match step {
        Step::Upscale => true,
        Step::Adjust => false,
        Step::Redraw | Step::Keep => bail!("this isn't available for GIFs"),
    };
    let scale = if upscale { settings.scale } else { 1 };
    emit(Event::Progress(id, 0.0));
    let decoder = GifDecoder::new(BufReader::new(File::open(path)?)).context("opening GIF")?;
    let raw = decoder.into_frames().collect_frames().context("decoding GIF")?;
    if raw.is_empty() {
        bail!("GIF has no frames");
    }

    // Merge runs of identical frames: pauses in GIFs are often stored as repeated frames.
    let mut frames: Vec<(image::RgbaImage, u32)> = Vec::new();
    for f in raw {
        let (n, d) = f.delay().numer_denom_ms();
        let ms = n / d.max(1);
        let buf = f.into_buffer();
        let buf = if edits.pre.is_identity() { buf } else { edits.pre.apply(buf, 1.0) };
        match frames.last_mut() {
            Some((prev, delay)) if *prev == buf => *delay += ms,
            _ => frames.push((buf, ms)),
        }
    }
    let (w, h) = frames[0].0.dimensions();
    let (tw, th) = (w * scale, h * scale);
    let webp = ext_of(out) == "webp";
    if !webp && (tw > u16::MAX as u32 || th > u16::MAX as u32) {
        bail!("output would exceed the GIF size limit of 65535px");
    }
    let transparent = frames.iter().any(|(f, _)| f.pixels().any(|p| p.0[3] < 255));

    let work = WorkDir::new()?;
    let sigma = settings.gif_smoothing.sigma();
    if upscale {
        frames.par_iter().enumerate().try_for_each(|(k, (f, _))| {
        let path = work.input().join(format!("{k:05}.png"));
        match sigma {
            Some(s) => image::imageops::blur(f, s).save(path),
            None => f.save(path),
        }
    })?;

    let n = frames.len();
    engine.run_dir(&work.input(), &work.output(), &settings.run_options(settings.gif_model), cancel, |done| {
        emit(Event::Progress(id, done as f32 / n as f32 * 0.7));
    })?;
    }

    let upscaled: Vec<AnimFrame> = frames
        .par_iter()
        .enumerate()
        .map(|(k, (frame, delay))| -> Result<AnimFrame> {
            let mut rgba = if upscale {
                let up = image::open(work.output().join(format!("{k:05}.png")))
                    .with_context(|| format!("frame {k} was not upscaled"))?;
                fit(up, tw, th).into_rgba8()
            } else {
                frame.clone()
            };
            if !edits.post.is_identity() {
                rgba = edits.post.apply(rgba, 1.0);
            }
            for p in rgba.pixels_mut() {
                if !transparent || p.0[3] >= 128 {
                    p.0[3] = 255;
                } else {
                    p.0 = [0, 0, 0, 0];
                }
            }
            Ok(AnimFrame { image: rgba, delay_ms: *delay })
        })
        .collect::<Result<_>>()?;
    drop(frames);
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    emit(Event::Progress(id, 0.75));

    write_atomic(out, |w| {
        if webp {
            animenc::encode_webp(w, &upscaled, settings.webp_quality as f32)
        } else {
            animenc::encode_gif(w, &upscaled, &|p| emit(Event::Progress(id, 0.75 + p * 0.24)))
        }
    })?;
    Ok((tw, th))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn adjust(item: WorkItem) -> Vec<Event> {
        // Adjusting must never start the engine, so a missing one is fine.
        let engine = Engine { bin: "/nonexistent".into(), models: "/nonexistent".into() };
        let events = Mutex::new(Vec::new());
        run(&engine, vec![item], &Settings::default(), &AtomicBool::new(false), &|e| events.lock().unwrap().push(e));
        events.into_inner().unwrap()
    }

    fn item(path: PathBuf, output: PathBuf) -> WorkItem {
        let mut edits = Edits::default();
        edits.post.exposure = 1.0;
        WorkItem {
            id: 0,
            path,
            edits: Arc::new(edits),
            overwrite: true,
            output: Some(output),
            redrawn: None,
            source: None,
            step: Step::Adjust,
            redraw: false,
            apply: false,
        }
    }

    #[test]
    fn adjusting_keeps_the_size() {
        let work = WorkDir::new().unwrap();
        let (src, out) = (work.0.join("a.png"), work.0.join("b.png"));
        let gray = RgbaImage::from_pixel(20, 10, image::Rgba([80, 80, 80, 255]));
        gray.save(&src).unwrap();
        adjust(item(src.clone(), out.clone()));
        let saved = image::open(&out).unwrap().into_rgba8();
        assert_eq!(saved.dimensions(), (20, 10));
        assert!(saved.get_pixel(5, 5).0[0] > 80);

        // Applying returns the image, and works on the working image rather than the file.
        let source = Some(Arc::new(RgbaImage::from_pixel(7, 9, image::Rgba([80, 80, 80, 255]))));
        let events = adjust(WorkItem { source, apply: true, ..item(src, out) });
        assert!(events.iter().any(|e| matches!(e, Event::Applied(i) if i.dimensions() == (7, 9))), "{events:?}");
    }

    #[test]
    fn adjusting_a_gif_keeps_its_frames() {
        let work = WorkDir::new().unwrap();
        let (src, out) = (work.0.join("a.gif"), work.0.join("b.gif"));
        let frames: Vec<AnimFrame> = [40u8, 120]
            .map(|v| AnimFrame { image: RgbaImage::from_pixel(16, 12, image::Rgba([v, v, v, 255])), delay_ms: 100 })
            .into();
        animenc::encode_gif(File::create(&src).unwrap(), &frames, &|_| {}).unwrap();
        let events = adjust(item(src, out.clone()));
        assert!(events.iter().any(|e| matches!(e, Event::Done { size: (16, 12), .. })), "{events:?}");
        let saved = GifDecoder::new(BufReader::new(File::open(out).unwrap())).unwrap().into_frames().collect_frames().unwrap();
        assert_eq!(saved.len(), 2);
    }
}
