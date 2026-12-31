//! The desktop GUI.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui::{
    self, Align, Color32, ColorImage, Layout, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Vec2, pos2, vec2,
};
use image::codecs::gif::GifDecoder;
use image::{AnimationDecoder, RgbaImage};

use crate::adjust::{self, Channel, ColorTone, Edits, Stage, Style};
use crate::engine::{Engine, Model};
use crate::pipeline::{self, AnimFormat, Event, IMAGE_EXTS, OutFormat, Settings, Smoothing, Step, WorkItem};
use crate::redraw::{self, Flux, Generate, Mode, Shape};
use crate::spell::{self, Speller};
use crate::theme;

const SETTINGS_KEY: &str = "settings";
const THEME_KEY: &str = "theme";
const WORDS_KEY: &str = "spelling_words";
const THUMB: u32 = 96;

pub fn run(initial: Vec<PathBuf>) -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("rimgup")
            .with_app_id("rimgup")
            .with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).expect("valid icon"))
            .with_inner_size([1320.0, 820.0])
            .with_min_inner_size([960.0, 600.0])
            .with_drag_and_drop(true),
        event_loop_builder: Some(Box::new(|builder| {
            // winit has no file drag-and-drop on Wayland, so run through XWayland when it is
            // available. RIMGUP_WAYLAND=1 opts back into native Wayland.
            use winit::platform::x11::EventLoopBuilderExtX11;
            if std::env::var_os("DISPLAY").is_some() && std::env::var_os("RIMGUP_WAYLAND").is_none() {
                builder.with_x11();
            }
        })),
        ..Default::default()
    };
    eframe::run_native("rimgup", options, Box::new(|cc| {
        let mut app = App::new(cc);
        app.add_paths(initial);
        Ok(Box::new(app))
    }))
}

// ---------------------------------------------------------------------------------------------

enum Msg {
    Pipeline(Event),
    InstallProgress(f32),
    Installed(Result<Engine, String>),
    Gpus(Vec<(u32, String)>),
    ModelProgress(Model, f32),
    ModelInstalled(Model, Result<(), String>),
    Scanned(Vec<PathBuf>),
    Thumb { id: usize, image: ColorImage, dims: (u32, u32) },
    ThumbFailed,
    Preview { id: usize, after: bool, frames: Result<Vec<(ColorImage, f64)>, String> },
    LiveSource { id: usize, revision: u64, src: Result<LiveSource, String> },
    Rendered { id: usize, generation: u64, before: ColorImage, after: ColorImage },
    AiPreview { key: AiKey, result: Result<Arc<RgbaImage>, String> },
    FluxProgress(f32),
    FluxInstalled(Result<(), String>),
    RedrawProgress(f32),
    GenerateProgress(f32),
    Generated(Generate, Arc<RgbaImage>),
    GenerateDone(Result<(), String>),
    Redrawn { key: RedrawKey, result: Result<Arc<RgbaImage>, String> },
}

/// Sender that wakes the UI whenever a message is delivered.
#[derive(Clone)]
struct Tx {
    tx: Sender<Msg>,
    ctx: egui::Context,
}

impl Tx {
    fn send(&self, msg: Msg) {
        let _ = self.tx.send(msg);
        self.ctx.request_repaint();
    }
}

enum EngineState {
    Missing,
    Installing(f32),
    Ready(Engine),
    Error(String),
}

#[derive(Clone, PartialEq)]
enum Status {
    Pending,
    Queued,
    Running(f32),
    Done { output: PathBuf, size: (u32, u32), secs: f32 },
    Skipped(PathBuf),
    Failed(String),
}

impl Status {
    fn progress(&self) -> f32 {
        match self {
            Status::Pending | Status::Queued => 0.0,
            Status::Running(f) => *f,
            _ => 1.0,
        }
    }
    fn output(&self) -> Option<&Path> {
        match self {
            Status::Done { output, .. } | Status::Skipped(output) => Some(output),
            _ => None,
        }
    }
}

struct Item {
    id: usize,
    path: PathBuf,
    name: String,
    is_gif: bool,
    bytes: u64,
    dims: Option<(u32, u32)>,
    status: Status,
    thumb: Option<TextureHandle>,
    thumb_requested: bool,
    /// Edits for this image only; `None` uses the shared edits.
    edits: Option<Arc<Edits>>,
    /// Re-process even if the output exists, because the edits changed after it was written.
    overwrite: bool,
    /// The working image once steps were applied; `None` uses the file. In memory only.
    source: Option<Arc<RgbaImage>>,
    /// For images made from text, which have no file: how and what was generated.
    generated: Option<(Generate, Arc<RgbaImage>)>,
    /// The working image that was last written to a file, if any.
    saved: std::sync::Weak<RgbaImage>,
    /// Counts changes to the working image.
    revision: u64,
    /// The working image already includes a redraw, so upscaling doesn't redraw it again.
    redraw_applied: bool,
    undo: Vec<Snapshot>,
}

impl Item {
    fn new(id: usize, path: PathBuf) -> Item {
        Item {
            id,
            name: path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
            is_gif: pipeline::is_gif(&path),
            bytes: std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
            path,
            dims: None,
            status: Status::Pending,
            thumb: None,
            thumb_requested: false,
            edits: None,
            overwrite: false,
            source: None,
            generated: None,
            saved: Default::default(),
            revision: 0,
            redraw_applied: false,
            undo: Vec::new(),
        }
    }

    /// Whether the working image differs from the original.
    fn has_steps(&self) -> bool {
        match (&self.source, &self.generated) {
            (Some(s), Some((_, g))) => !Arc::ptr_eq(s, g),
            (s, _) => s.is_some(),
        }
    }

    /// Whether removing this item would lose an image that exists only in memory: one made from
    /// text, or one with applied steps.
    fn unsaved(&self) -> bool {
        self.source.as_ref().is_some_and(|s| !std::ptr::eq(self.saved.as_ptr(), Arc::as_ptr(s)))
    }

    fn mark_saved(&mut self) {
        self.saved = self.source.as_ref().map(Arc::downgrade).unwrap_or_default();
    }
}

/// Thumbnails of the selected image in every style and colour tone.
#[derive(Default)]
struct Looks {
    /// The image they were made from; `None` for the sample shown while nothing is selected.
    source: Option<std::sync::Weak<RgbaImage>>,
    styles: Vec<TextureHandle>,
    tones: Vec<TextureHandle>,
}

impl Looks {
    const SIZE: (u32, u32) = (144, 96);

    fn update(&mut self, ctx: &egui::Context, image: Option<&Arc<RgbaImage>>) {
        let current = match (&self.source, image) {
            (Some(old), Some(new)) => std::ptr::eq(old.as_ptr(), Arc::as_ptr(new)),
            (None, None) => true,
            _ => false,
        };
        if current && !self.styles.is_empty() {
            return;
        }
        let (tw, th) = Self::SIZE;
        let small = match image {
            Some(img) => {
                // The largest centred area with the thumbnail's shape.
                let (w, h) = img.dimensions();
                let cw = w.min((h * tw).div_ceil(th)).max(1);
                let ch = h.min((w * th).div_ceil(tw)).max(1);
                let crop = image::imageops::crop_imm(&**img, (w - cw) / 2, (h - ch) / 2, cw, ch);
                image::imageops::thumbnail(&*crop, tw, th)
            }
            None => RgbaImage::from_fn(tw, th, |x, y| {
                let c = egui::ecolor::Hsva::new(x as f32 / tw as f32, 0.65, 1.0 - 0.8 * y as f32 / th as f32, 1.0).to_srgb();
                image::Rgba([c[0], c[1], c[2], 255])
            }),
        };
        let render = |name: &str, stage: Stage| {
            let out = stage.apply(small.clone(), 1.0);
            let image = ColorImage::from_rgba_unmultiplied([tw as usize, th as usize], out.as_raw());
            ctx.load_texture(name, image, egui::TextureOptions::LINEAR)
        };
        self.styles = Style::ALL.iter().map(|s| render(s.label(), s.applied_to(&Stage::default()))).collect();
        self.tones = ColorTone::ALL.iter().map(|&tone| render(tone.label(), Stage { tone, ..Stage::default() })).collect();
        self.source = image.map(Arc::downgrade);
    }
}

/// Something that would lose unsaved images, waiting for the user to confirm it.
enum Discard {
    Remove(Vec<usize>),
    Close,
}

const MAX_UNDO: usize = 5;

/// State of an item before a step was applied.
struct Snapshot {
    source: Option<Arc<RgbaImage>>,
    edits: Option<Arc<Edits>>,
    redraw_applied: bool,
}

/// An export or apply of one item, which leaves its place in the queue alone.
struct Single {
    step: Step,
    /// The item's status to return to.
    status: Status,
    result: Option<Result<Outcome, String>>,
}

enum Outcome {
    Saved(PathBuf),
    Image(Arc<RgbaImage>),
}

struct Job {
    single: Option<Single>,
    cancel: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    ids: Vec<usize>,
    started: Instant,
}

/// Animated (or single-frame) texture with per-frame end times in seconds.
struct Anim {
    frames: Vec<(TextureHandle, f64)>,
    total: f64,
}

impl Anim {
    fn new(ctx: &egui::Context, name: &str, frames: Vec<(ColorImage, f64)>) -> Anim {
        let mut t = 0.0;
        let frames = frames
            .into_iter()
            .enumerate()
            .map(|(i, (img, delay))| {
                // Browsers treat tiny GIF delays as 100ms; match that so previews look right.
                t += if delay < 0.02 { 0.1 } else { delay };
                (ctx.load_texture(format!("{name}-{i}"), img, TextureOptions::LINEAR), t)
            })
            .collect();
        Anim { frames, total: t }
    }

    fn current(&self, ctx: &egui::Context) -> &TextureHandle {
        if self.frames.len() == 1 {
            return &self.frames[0].0;
        }
        let now = ctx.input(|i| i.time) % self.total;
        let idx = self.frames.partition_point(|(_, end)| *end <= now).min(self.frames.len() - 1);
        ctx.request_repaint_after(std::time::Duration::from_secs_f64((self.frames[idx].1 - now).max(0.01)));
        &self.frames[idx].0
    }

    fn aspect(&self) -> f32 {
        let [w, h] = self.frames[0].0.size();
        w as f32 / h.max(1) as f32
    }
}

/// Zoom/pan/split state of the compare view.
struct View {
    split: f32,
    zoom: f32,
    center: Vec2,
    dragging_split: bool,
}

impl Default for View {
    fn default() -> Self {
        View { split: 0.5, zoom: 1.0, center: vec2(0.5, 0.5), dragging_split: false }
    }
}

#[derive(Default)]
struct Preview {
    id: Option<usize>,
    before: Option<Result<Anim, String>>,
    after: Option<Result<Anim, String>>,
    after_requested: bool,
    view: View,
}

impl Preview {
    fn reset(&mut self, id: Option<usize>) {
        *self = Preview { id, ..Default::default() };
    }
}

/// Longest side of the image the live editor works on.
const LIVE_SIZE: u32 = 1280;
/// Longest side of the AI result the live editor applies after-AI edits to.
const LIVE_AI_SIZE: u32 = 2048;

/// The selected image, decoded at preview size for live editing.
struct LiveSource {
    id: usize,
    image: Arc<RgbaImage>,
    /// Size of the real file.
    full: (u32, u32),
    is_gif: bool,
    histograms: Box<[[u32; 256]; 4]>,
}

/// Everything a redraw depends on. A finished redraw is only used while this still matches.
#[derive(Clone, PartialEq)]
struct RedrawKey {
    id: usize,
    revision: u64,
    pre: Stage,
    opts: redraw::Options,
    gpu: Option<u32>,
}

/// Choices in the Generate tab. In memory only.
struct GenerateOptions {
    spec: Generate,
    /// Pick a new seed on every run.
    random_seed: bool,
    count: u32,
}

struct GenerateJob {
    progress: f32,
    cancel: Arc<AtomicBool>,
    worker: std::thread::JoinHandle<()>,
}

struct RedrawJob {
    key: RedrawKey,
    progress: f32,
    cancel: Arc<AtomicBool>,
    worker: std::thread::JoinHandle<()>,
}

/// Everything an AI preview depends on; a new one runs when this changes.
#[derive(Clone, PartialEq)]
struct AiKey {
    id: usize,
    revision: u64,
    pre: Stage,
    model: Model,
    scale: u32,
    smoothing: Option<f32>,
    gpu: Option<u32>,
    tile: u32,
    tta: bool,
    redraw: Option<RedrawKey>,
}

/// Everything a rendered live preview depends on.
#[derive(Clone, PartialEq)]
struct RenderKey {
    id: usize,
    edits: Edits,
    scale: u32,
    ai: Option<AiKey>,
    redraw: Option<RedrawKey>,
}

struct RenderRequest {
    id: usize,
    generation: u64,
    source: Arc<RgbaImage>,
    full: (u32, u32),
    scale: u32,
    ai: Option<Arc<RgbaImage>>,
    redrawn: Option<Arc<RgbaImage>>,
    edits: Edits,
}

struct AiJob {
    key: AiKey,
    cancel: Arc<AtomicBool>,
    worker: std::thread::JoinHandle<()>,
}

/// State of the live edit preview. Everything here is in memory only.
#[derive(Default)]
struct Live {
    /// The item the live view is for; `source` is `None` while it loads.
    target: Option<usize>,
    source: Option<Result<LiveSource, String>>,
    with_ai: bool,
    ai: Option<(AiKey, Result<Arc<RgbaImage>, String>)>,
    ai_job: Option<AiJob>,
    /// When the wanted AI preview last changed, for debouncing.
    ai_changed: Option<Instant>,
    renderer: Option<Sender<RenderRequest>>,
    sent: Option<RenderKey>,
    generation: u64,
    shown: u64,
    before: Option<Anim>,
    after: Option<Anim>,
}

impl Live {
    fn source(&self) -> Option<&LiveSource> {
        self.source.as_ref().and_then(|s| s.as_ref().ok())
    }

    fn rendering(&self) -> bool {
        self.shown < self.generation
    }

    fn stop_ai(&mut self) {
        if let Some(job) = &self.ai_job {
            job.cancel.store(true, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Upscale,
    Generate,
    Redraw,
    Adjust,
}

pub struct App {
    settings: Settings,
    engine: EngineState,
    gpus: Vec<(u32, String)>,
    /// Models currently downloading, with progress, and the last download error.
    model_downloads: HashMap<Model, f32>,
    model_error: Option<String>,
    /// Which model the sidebar cards are editing.
    editing_gif_model: bool,
    items: Vec<Item>,
    known: HashSet<PathBuf>,
    next_id: usize,
    selected: Option<usize>,
    job: Option<Job>,
    preview: Preview,
    tab: Tab,
    /// Shared edits for every image without its own. Kept in memory only.
    edits: Edits,
    edit_after_ai: bool,
    curve_channel: Channel,
    curve_drag: Option<usize>,
    edit_clipboard: Option<Edits>,
    /// Show the live edit instead of the saved result.
    live_mode: bool,
    live: Live,
    /// Whether the redraw model is installed, its download progress and the last error.
    flux_ready: bool,
    flux_download: Option<(f32, Arc<AtomicBool>)>,
    flux_error: Option<String>,
    redraw_job: Option<RedrawJob>,
    generate: GenerateOptions,
    generate_job: Option<GenerateJob>,
    generate_error: Option<String>,
    discard: Option<Discard>,
    looks: Looks,
    speller: Speller,
    /// Close without asking about unsaved images: the user agreed, or a signal told us to quit.
    close_confirmed: Arc<AtomicBool>,
    /// Finished redraws by item, reused by exports. In memory only.
    redraws: HashMap<usize, (RedrawKey, Result<Arc<RgbaImage>, String>)>,
    notice: Option<(String, Color32)>,
    scanning: usize,
    tx: Tx,
    rx: Receiver<Msg>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> App {
        let theme = cc.storage.and_then(|s| eframe::get_value(s, THEME_KEY)).unwrap_or_default();
        theme::apply(&cc.egui_ctx, theme);
        let settings = cc.storage.and_then(|s| eframe::get_value(s, SETTINGS_KEY)).unwrap_or_default();
        let (tx, rx) = channel();
        let tx = Tx { tx, ctx: cc.egui_ctx.clone() };
        let engine = match Engine::locate() {
            Some(e) => {
                spawn_gpu_probe(&e, &tx);
                EngineState::Ready(e)
            }
            None => EngineState::Missing,
        };
        std::thread::spawn(pipeline::cleanup_stale_workdirs);
        // Close gracefully on Ctrl+C / SIGTERM so `on_exit` stops the engine and cleans up.
        let ctx = cc.egui_ctx.clone();
        let close_confirmed = Arc::new(AtomicBool::new(false));
        let quit = close_confirmed.clone();
        crate::on_terminate(move || {
            quit.store(true, Ordering::Relaxed);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            ctx.request_repaint();
        });
        let words = cc.storage.and_then(|s| eframe::get_value(s, WORDS_KEY)).unwrap_or_default();
        let ctx = cc.egui_ctx.clone();
        let speller = Speller::new(words, move || ctx.request_repaint());
        let mut preview = Preview::default();
        preview.reset(None);
        App {
            settings,
            engine,
            gpus: Vec::new(),
            model_downloads: HashMap::new(),
            model_error: None,
            editing_gif_model: false,
            items: Vec::new(),
            known: HashSet::new(),
            next_id: 0,
            selected: None,
            job: None,
            preview,
            tab: Tab::Upscale,
            edits: Edits::default(),
            edit_after_ai: false,
            curve_channel: Channel::Rgb,
            curve_drag: None,
            edit_clipboard: None,
            live_mode: false,
            live: Live { renderer: Some(spawn_renderer(&tx)), ..Default::default() },
            flux_ready: Flux::locate().is_some(),
            flux_download: None,
            flux_error: None,
            redraw_job: None,
            generate: GenerateOptions {
                spec: Generate { prompt: String::new(), shape: Shape::Square, seed: 42 },
                random_seed: true,
                count: 1,
            },
            generate_job: None,
            generate_error: None,
            discard: None,
            looks: Looks::default(),
            speller,
            close_confirmed,
            redraws: HashMap::new(),
            notice: None,
            scanning: 0,
            tx,
            rx,
        }
    }

    // --- state handling -----------------------------------------------------------------------

    fn handle_messages(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Msg::Pipeline(ev) => self.handle_event(ev),
                Msg::InstallProgress(p) => self.engine = EngineState::Installing(p),
                Msg::Installed(Ok(e)) => {
                    spawn_gpu_probe(&e, &self.tx);
                    self.engine = EngineState::Ready(e);
                    self.notice = Some(("Engine installed — ready to upscale.".into(), theme::good()));
                }
                Msg::Installed(Err(e)) => self.engine = EngineState::Error(e),
                Msg::Gpus(g) => self.gpus = g,
                Msg::ModelProgress(m, p) => {
                    self.model_downloads.insert(m, p);
                }
                Msg::ModelInstalled(m, res) => {
                    self.model_downloads.remove(&m);
                    match res {
                        Ok(()) => self.notice = Some((format!("{} downloaded.", m.label()), theme::good())),
                        Err(e) => self.model_error = Some(format!("{}: {e}", m.label())),
                    }
                }
                Msg::Scanned(paths) => {
                    self.scanning = self.scanning.saturating_sub(1);
                    self.add_paths(paths);
                }
                Msg::Thumb { id, image, dims } => {
                    if let Some(item) = self.item_mut(id) {
                        item.thumb = Some(ctx.load_texture(format!("thumb-{id}"), image, TextureOptions::LINEAR));
                        item.dims = Some(dims);
                    }
                }
                Msg::ThumbFailed => {}
                Msg::LiveSource { id, revision, src } => {
                    if self.live.target == Some(id) && self.item(id).is_some_and(|i| i.revision == revision) {
                        self.live.source = Some(src);
                    }
                }
                Msg::Rendered { id, generation, before, after } => {
                    if self.live.source().is_some_and(|s| s.id == id) && generation > self.live.shown {
                        self.live.shown = generation;
                        self.live.before = Some(Anim::new(ctx, "live-before", vec![(before, 0.0)]));
                        self.live.after = Some(Anim::new(ctx, "live-after", vec![(after, 0.0)]));
                    }
                }
                Msg::AiPreview { key, result } => {
                    if self.live.ai_job.as_ref().is_some_and(|j| j.key == key) {
                        self.live.ai_job = None;
                    }
                    let cancelled = result.as_ref().is_err_and(|e| e.contains("cancelled"));
                    if !cancelled && self.live.source().is_some_and(|s| s.id == key.id) {
                        self.live.ai = Some((key, result));
                    }
                }
                Msg::FluxProgress(p) => {
                    if let Some((progress, _)) = &mut self.flux_download {
                        *progress = p;
                    }
                }
                Msg::FluxInstalled(res) => {
                    let cancelled = self.flux_download.take().is_some_and(|(_, c)| c.load(Ordering::Relaxed));
                    match res {
                        Ok(()) => {
                            self.flux_ready = true;
                            self.notice = Some(("Image model downloaded.".into(), theme::good()));
                        }
                        Err(_) if cancelled => {}
                        Err(e) => self.flux_error = Some(e),
                    }
                }
                Msg::RedrawProgress(p) => {
                    if let Some(job) = &mut self.redraw_job {
                        job.progress = p;
                    }
                }
                Msg::GenerateProgress(p) => {
                    if let Some(job) = &mut self.generate_job {
                        job.progress = p;
                    }
                }
                Msg::Generated(spec, image) => self.add_generated(spec, image),
                Msg::GenerateDone(result) => {
                    let cancelled = self.generate_job.take().is_some_and(|j| j.cancel.load(Ordering::Relaxed));
                    if let Err(e) = result
                        && !cancelled
                    {
                        self.generate_error = Some(e);
                    }
                }
                Msg::Redrawn { key, result } => {
                    let cancelled = self.redraw_job.take().is_some_and(|j| j.cancel.load(Ordering::Relaxed));
                    if !cancelled && self.item(key.id).is_some() {
                        self.redraws.insert(key.id, (key, result));
                    }
                }
                Msg::Preview { id, after, frames } => {
                    if self.preview.id == Some(id) {
                        let anim = frames.map(|f| Anim::new(ctx, &format!("pv-{id}-{after}"), f));
                        if after {
                            self.preview.after = Some(anim);
                        } else {
                            self.preview.before = Some(anim);
                        }
                    }
                }
            }
        }
    }

    fn handle_event(&mut self, ev: Event) {
        let single = self.job.as_mut().and_then(|j| j.single.as_mut());
        match (single, ev) {
            (Some(s), Event::Done { output, .. }) => s.result = Some(Ok(Outcome::Saved(output))),
            (Some(s), Event::Applied(image)) => s.result = Some(Ok(Outcome::Image(image))),
            (Some(s), Event::Failed(_, e)) => s.result = Some(Err(e)),
            (_, ev) => self.handle_queue_event(ev),
        }
    }

    fn handle_queue_event(&mut self, ev: Event) {
        match ev {
            Event::Applied(..) => {}
            Event::Progress(id, f) => self.set_status(id, Status::Running(f)),
            Event::Done { id, output, size, secs } => self.set_status(id, Status::Done { output, size, secs }),
            Event::Skipped { id, output } => self.set_status(id, Status::Skipped(output)),
            Event::Failed(id, e) => self.set_status(id, Status::Failed(e)),
            Event::Finished { cancelled } => {
                if let Some(mut job) = self.job.take() {
                    if let Some(single) = job.single.take() {
                        self.finish_single(job.ids[0], single, cancelled);
                        return;
                    }
                    let failed = self.count(&job.ids, |s| matches!(s, Status::Failed(_)));
                    let done = self.count(&job.ids, |s| matches!(s, Status::Done { .. }));
                    let secs = job.started.elapsed().as_secs_f32();
                    self.notice = Some(if cancelled {
                        ("Cancelled.".into(), theme::warn())
                    } else if failed > 0 {
                        (format!("Finished with {failed} failed ({done} upscaled in {}).", fmt_secs(secs)), theme::warn())
                    } else {
                        (format!("All done — {done} upscaled in {}.", fmt_secs(secs)), theme::good())
                    });
                    for id in job.ids {
                        if let Some(it) = self.item_mut(id)
                            && matches!(it.status, Status::Queued | Status::Running(_))
                        {
                            it.status = Status::Pending;
                        }
                    }
                }
            }
        }
    }

    fn set_status(&mut self, id: usize, status: Status) {
        let finished = status.output().is_some();
        if let Some(item) = self.item_mut(id) {
            if finished {
                item.overwrite = false;
                item.mark_saved();
            }
            item.status = status;
        }
        if finished && self.preview.id == Some(id) {
            self.preview.after = None;
            self.preview.after_requested = false;
        }
    }

    fn count(&self, ids: &[usize], f: impl Fn(&Status) -> bool) -> usize {
        self.items.iter().filter(|i| ids.contains(&i.id) && f(&i.status)).count()
    }

    fn item_mut(&mut self, id: usize) -> Option<&mut Item> {
        self.items.iter_mut().find(|i| i.id == id)
    }

    fn item(&self, id: usize) -> Option<&Item> {
        self.items.iter().find(|i| i.id == id)
    }

    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        let mut dirs = Vec::new();
        let mut added = 0;
        for path in paths {
            if path.is_dir() {
                dirs.push(path);
                continue;
            }
            if !is_supported(&path) || !self.known.insert(path.clone()) {
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.items.push(Item::new(id, path));
            added += 1;
        }
        if self.selected.is_none() && added > 0 {
            self.selected = self.items.last().map(|i| i.id);
        }
        for dir in dirs {
            self.scanning += 1;
            let tx = self.tx.clone();
            std::thread::spawn(move || tx.send(Msg::Scanned(scan_dir(&dir))));
        }
    }

    /// Removes the items `which` picks, asking first if that would lose unsaved images.
    fn remove(&mut self, which: impl Fn(&Item) -> bool) {
        let running = self.job.as_ref().map(|j| j.ids.as_slice()).unwrap_or_default();
        let picked: Vec<&Item> = self.items.iter().filter(|i| !running.contains(&i.id) && which(i)).collect();
        let unsaved = picked.iter().any(|i| i.unsaved());
        let ids = picked.iter().map(|i| i.id).collect();
        if unsaved {
            self.discard = Some(Discard::Remove(ids));
        } else {
            self.remove_ids(ids);
        }
    }

    /// Holds back closing the window while there are unsaved images, and asks about discarding them.
    fn confirm_discard(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) && !self.close_confirmed.load(Ordering::Relaxed) && self.items.iter().any(Item::unsaved) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.discard = Some(Discard::Close);
        }
        let Some(discard) = &self.discard else { return };
        let closing = matches!(discard, Discard::Close);
        let unsaved: Vec<&Item> = self
            .items
            .iter()
            .filter(|i| i.unsaved() && if let Discard::Remove(ids) = discard { ids.contains(&i.id) } else { true })
            .collect();
        let title = match unsaved.len() {
            1 => "Discard 1 unsaved image?".to_string(),
            n => format!("Discard {n} unsaved images?"),
        };
        let mut names: Vec<&str> = unsaved.iter().take(4).map(|i| i.name.as_str()).collect();
        let more = format!("and {} more", unsaved.len().saturating_sub(4));
        if unsaved.len() > 4 {
            names.push(&more);
        }
        let names = names.join("\n");
        let (mut confirmed, mut cancelled) = (false, false);
        let modal = egui::Modal::new(egui::Id::unique("discard")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.label(RichText::new(title).strong().size(17.0));
            ui.add_space(6.0);
            ui.label("Generated images and applied changes are only in memory. Export or upscale them to keep them.");
            ui.add_space(6.0);
            ui.label(RichText::new(names).color(theme::muted()));
            ui.add_space(12.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                cancelled = ui.add(accent_button("Keep them", vec2(110.0, 32.0))).clicked();
                let label = if closing { "Discard and close" } else { "Discard" };
                confirmed = ui.add(egui::Button::new(RichText::new(label).color(theme::bad())).min_size(vec2(90.0, 32.0))).clicked();
            });
        });
        if confirmed {
            match self.discard.take() {
                Some(Discard::Remove(ids)) => self.remove_ids(ids),
                Some(Discard::Close) => {
                    self.close_confirmed.store(true, Ordering::Relaxed);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                None => {}
            }
        } else if cancelled || modal.should_close() {
            self.discard = None;
        }
    }

    fn remove_ids(&mut self, remove: Vec<usize>) {
        let running: HashSet<usize> = self.job.as_ref().map(|j| j.ids.iter().copied().collect()).unwrap_or_default();
        self.items.retain(|i| running.contains(&i.id) || !remove.contains(&i.id));
        self.known = self.items.iter().map(|i| i.path.clone()).collect();
        let ids: HashSet<usize> = self.items.iter().map(|i| i.id).collect();
        self.redraws.retain(|id, _| ids.contains(id));
        if let Some(job) = &self.redraw_job
            && !ids.contains(&job.key.id)
        {
            job.cancel.store(true, Ordering::Relaxed);
        }
        if self.selected.is_some_and(|id| self.item(id).is_none()) {
            self.selected = None;
        }
    }

    /// Describes running `step` on item `id` with its current edits and working image.
    fn work_item(&self, item: &Item, step: Step) -> WorkItem {
        let redraw = step == Step::Upscale && self.redraws_on_upscale(item);
        WorkItem {
            id: item.id,
            path: item.path.clone(),
            edits: Arc::new(self.edits_for(Some(item.id)).clone()),
            overwrite: item.overwrite,
            output: None,
            redrawn: if redraw || step == Step::Redraw { self.redrawn_for(item.id) } else { None },
            source: item.source.clone(),
            step,
            redraw,
            apply: false,
        }
    }

    fn start(&mut self) {
        let work = self
            .items
            .iter()
            .filter(|i| matches!(i.status, Status::Pending | Status::Failed(_)))
            .map(|i| self.work_item(i, Step::Upscale))
            .collect();
        self.run_job(work, None);
    }

    /// Runs `step` on item `id` and makes the result its new working image.
    fn apply(&mut self, id: usize, step: Step) {
        let Some(item) = self.item(id) else { return };
        let work = WorkItem { apply: true, ..self.work_item(item, step) };
        let single = Single { step, status: item.status.clone(), result: None };
        self.run_job(vec![work], Some(single));
    }

    /// Asks where to save item `id` (defaulting to next to the original) and runs only `step` on
    /// it. The item keeps its place in the queue.
    fn export(&mut self, id: usize, step: Step) {
        let Some(item) = self.item(id) else { return };
        let default = pipeline::output_path(&item.path, &Settings { out_dir: None, ..self.settings.clone() }, step);
        let mut dialog = rfd::FileDialog::new().set_title("Export").set_file_name(default.file_name().unwrap_or_default().to_string_lossy());
        // Generated images point at a folder that may not exist yet.
        if let Some(dir) = item.path.ancestors().skip(1).find(|d| d.is_dir()) {
            dialog = dialog.set_directory(dir);
        }
        dialog = if item.is_gif {
            dialog.add_filter("GIF", &["gif"]).add_filter("Animated WebP", &["webp"])
        } else {
            dialog.add_filter("Image", &["png", "jpg", "jpeg", "webp"])
        };
        let Some(mut out) = dialog.save_file() else { return };
        let allowed: &[&str] = if item.is_gif { &["gif", "webp"] } else { &["png", "jpg", "jpeg", "webp"] };
        let ext = out.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if !allowed.contains(&ext.as_str()) {
            out.as_mut_os_string().push(format!(".{}", default.extension().unwrap_or_default().to_string_lossy()));
        }
        let work = WorkItem { overwrite: true, output: Some(out), ..self.work_item(item, step) };
        let single = Single { step, status: item.status.clone(), result: None };
        self.run_job(vec![work], Some(single));
    }

    /// Ends an export or apply: puts the item's queue status back and reports the outcome.
    fn finish_single(&mut self, id: usize, single: Single, cancelled: bool) {
        if let Some(item) = self.item_mut(id) {
            item.status = single.status;
            if matches!(single.result, Some(Ok(Outcome::Saved(_)))) {
                item.mark_saved();
            }
        }
        self.notice = Some(match single.result {
            Some(Ok(Outcome::Saved(path))) => (format!("Saved {}", path.display()), theme::good()),
            Some(Ok(Outcome::Image(image))) => {
                self.set_source(id, single.step, image);
                ("Applied. The next step builds on this image.".into(), theme::good())
            }
            _ if cancelled => ("Cancelled.".into(), theme::warn()),
            Some(Err(e)) => (e, theme::bad()),
            None => ("Nothing was produced.".into(), theme::warn()),
        });
    }

    /// Makes `image` the working image of item `id` and clears the settings baked into it.
    fn set_source(&mut self, id: usize, step: Step, image: Arc<RgbaImage>) {
        let mut edits = self.edits_for(Some(id)).clone();
        match step {
            Step::Redraw => edits.pre = Stage::default(),
            Step::Upscale | Step::Adjust => edits = Edits::default(),
            Step::Keep => {}
        }
        let own = (edits != self.edits).then(|| Arc::new(edits));
        let Some(idx) = self.items.iter().position(|i| i.id == id) else { return };
        let redrawn = step == Step::Redraw || step == Step::Upscale && self.redraws_on_upscale(&self.items[idx]);
        let item = &mut self.items[idx];
        item.undo.push(Snapshot { source: item.source.take(), edits: item.edits.take(), redraw_applied: item.redraw_applied });
        if item.undo.len() > MAX_UNDO {
            item.undo.remove(0);
        }
        item.source = Some(image);
        item.edits = own;
        item.redraw_applied |= redrawn;
        self.source_changed(id);
    }

    fn undo(&mut self, id: usize) {
        let Some(item) = self.item_mut(id) else { return };
        let Some(s) = item.undo.pop() else { return };
        (item.source, item.edits, item.redraw_applied) = (s.source, s.edits, s.redraw_applied);
        self.source_changed(id);
    }

    /// Drops every applied step; the file itself was never changed.
    fn revert(&mut self, id: usize) {
        let Some(item) = self.item_mut(id) else { return };
        item.source = item.generated.as_ref().map(|(_, image)| image.clone());
        item.redraw_applied = false;
        item.undo.clear();
        self.source_changed(id);
    }

    /// Refreshes everything derived from the working image of item `id`.
    fn source_changed(&mut self, id: usize) {
        if let Some(item) = self.item_mut(id) {
            item.revision += 1;
            item.thumb_requested = false;
            item.status = Status::Pending;
            item.overwrite = true;
        }
        self.notice = None;
        self.redraws.remove(&id);
        if self.preview.id == Some(id) {
            self.preview.after = None;
            self.preview.after_requested = false;
        }
        self.live.stop_ai();
        self.live.target = None;
        self.live_mode = true;
    }

    fn run_job(&mut self, work: Vec<WorkItem>, single: Option<Single>) {
        let EngineState::Ready(engine) = &self.engine else { return };
        if work.is_empty() || self.job.is_some() || self.model_busy() {
            return;
        }
        let ids: Vec<usize> = work.iter().map(|w| w.id).collect();
        for item in &mut self.items {
            if ids.contains(&item.id) {
                item.status = Status::Queued;
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.notice = None;
        let (engine, settings, tx) = (engine.clone(), self.settings.clone(), self.tx.clone());
        let flag = cancel.clone();
        let worker = std::thread::spawn(move || {
            pipeline::run(&engine, work, &settings, &flag, &|ev| tx.send(Msg::Pipeline(ev)));
        });
        self.job = Some(Job { single, cancel, worker: Some(worker), ids, started: Instant::now() });
    }

    /// Whether upscaling `item` redraws it first.
    fn redraws_on_upscale(&self, item: &Item) -> bool {
        self.settings.redraw.enabled && !item.is_gif && !item.redraw_applied
    }

    /// The redraw item `id` would get with the current options. GIFs get none.
    fn redraw_key(&self, id: usize) -> Option<RedrawKey> {
        let item = self.item(id)?;
        (!item.is_gif).then(|| {
            let mut opts = redraw::Options { enabled: true, ..self.settings.redraw.clone() };
            if opts.mode == Mode::Restore {
                opts.prompt.clear();
            }
            RedrawKey { id, revision: item.revision, pre: self.edits_for(Some(id)).pre.clone(), opts, gpu: self.settings.gpu }
        })
    }

    /// A finished redraw of item `id` that still matches the current options.
    fn redrawn_for(&self, id: usize) -> Option<Arc<RgbaImage>> {
        let key = self.redraw_key(id)?;
        self.redraws.get(&id).filter(|(k, _)| *k == key).and_then(|(_, r)| r.as_ref().ok().cloned())
    }

    /// Stores new redraw options and marks finished stills for processing again.
    fn set_redraw(&mut self, opts: redraw::Options) {
        let affects_queue = opts.enabled || self.settings.redraw.enabled;
        self.settings.redraw = opts;
        if !affects_queue {
            return;
        }
        let mut reset = Vec::new();
        for item in &mut self.items {
            if !item.is_gif && !item.redraw_applied && item.status.output().is_some() {
                item.status = Status::Pending;
                reset.push(item.id);
            }
        }
        if self.preview.id.is_some_and(|id| reset.contains(&id)) {
            self.preview.after = None;
            self.preview.after_requested = false;
        }
    }

    fn start_redraw(&mut self, id: usize) {
        let EngineState::Ready(engine) = &self.engine else { return };
        if self.model_busy() || self.job.is_some() {
            return;
        }
        let (Some(key), Some((path, source))) = (self.redraw_key(id), self.item(id).map(|i| (i.path.clone(), i.source.clone()))) else { return };
        self.live.stop_ai();
        let cancel = Arc::new(AtomicBool::new(false));
        let (engine, tx, flag, job_key) = (engine.clone(), self.tx.clone(), cancel.clone(), key.clone());
        let worker = std::thread::spawn(move || {
            let progress = |p| tx.send(Msg::RedrawProgress(p));
            let result = pipeline::redraw_file(&engine, &path, &source, &key.pre, &key.opts, key.gpu, &flag, progress)
                .map(Arc::new)
                .map_err(|e| format!("{e:#}"));
            tx.send(Msg::Redrawn { key, result });
        });
        self.redraw_job = Some(RedrawJob { key: job_key, progress: 0.0, cancel, worker });
    }

    /// Whether the image model is generating or previewing a redraw right now.
    fn model_busy(&self) -> bool {
        self.redraw_job.is_some() || self.generate_job.is_some()
    }

    fn start_generate(&mut self) {
        let EngineState::Ready(engine) = &self.engine else { return };
        if self.model_busy() || self.job.is_some() {
            return;
        }
        self.live.stop_ai();
        self.generate_error = None;
        let options = &mut self.generate;
        if options.random_seed {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            options.spec.seed = now.subsec_nanos() ^ now.as_secs() as u32;
        }
        let specs: Vec<Generate> =
            (0..options.count).map(|i| Generate { seed: options.spec.seed.wrapping_add(i), ..options.spec.clone() }).collect();
        let cancel = Arc::new(AtomicBool::new(false));
        let (engine, tx, flag, gpu) = (engine.clone(), self.tx.clone(), cancel.clone(), self.settings.gpu);
        let worker = std::thread::spawn(move || {
            let progress = |p| tx.send(Msg::GenerateProgress(p));
            let done = |spec, img| {
                tx.send(Msg::Generated(spec, Arc::new(img)));
                Ok(())
            };
            let result = pipeline::generate(&engine, specs, gpu, &flag, progress, done).map_err(|e| format!("{e:#}"));
            tx.send(Msg::GenerateDone(result));
        });
        self.generate_job = Some(GenerateJob { progress: 0.0, cancel, worker });
    }

    /// Queues an image made from text. It has no file, only a place to save results next to.
    fn add_generated(&mut self, spec: Generate, image: Arc<RgbaImage>) {
        let dir = dirs::picture_dir().or_else(dirs::home_dir).unwrap_or_default().join("rimgup");
        let path = dir.join(spec.file_name());
        if !self.known.insert(path.clone()) {
            // The same prompt, shape and seed give the same image.
            self.selected = self.items.iter().find(|i| i.path == path).map(|i| i.id);
            return;
        }
        let id = self.next_id;
        self.next_id += 1;
        self.items.push(Item { source: Some(image.clone()), generated: Some((spec, image)), ..Item::new(id, path) });
        self.selected = Some(id);
        if self.tab == Tab::Generate {
            self.live_mode = true;
        }
    }

    fn install_flux(&mut self) {
        let cancel = Arc::new(AtomicBool::new(false));
        self.flux_download = Some((0.0, cancel.clone()));
        self.flux_error = None;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let res = Flux::install(&cancel, |p| tx.send(Msg::FluxProgress(p))).map(|_| ()).map_err(|e| format!("{e:#}"));
            tx.send(Msg::FluxInstalled(res));
        });
    }

    fn install_engine(&mut self) {
        self.engine = EngineState::Installing(0.0);
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let res = Engine::install(|p| tx.send(Msg::InstallProgress(p))).map_err(|e| format!("{e:#}"));
            tx.send(Msg::Installed(res));
        });
    }

    fn has_model(&self, model: Model) -> bool {
        matches!(&self.engine, EngineState::Ready(e) if e.has_model(model))
    }

    fn download_model(&mut self, model: Model) {
        let EngineState::Ready(engine) = &self.engine else { return };
        if self.model_downloads.contains_key(&model) || engine.has_model(model) {
            return;
        }
        self.model_downloads.insert(model, 0.0);
        self.model_error = None;
        let (engine, tx) = (engine.clone(), self.tx.clone());
        std::thread::spawn(move || {
            let res = engine
                .install_model(model, |p| tx.send(Msg::ModelProgress(model, p)))
                .map_err(|e| format!("{e:#}"));
            tx.send(Msg::ModelInstalled(model, res));
        });
    }

    /// Models the pending queue needs that are not downloaded yet.
    fn missing_models(&self) -> Vec<Model> {
        let pending = |gif: bool| {
            self.items.iter().any(|i| i.is_gif == gif && matches!(i.status, Status::Pending | Status::Failed(_)))
        };
        let mut out = Vec::new();
        if pending(false) && !self.has_model(self.settings.model) {
            out.push(self.settings.model);
        }
        if pending(true) && !self.has_model(self.settings.gif_model) && !out.contains(&self.settings.gif_model) {
            out.push(self.settings.gif_model);
        }
        out
    }

    fn request_thumb(&mut self, idx: usize) {
        let item = &mut self.items[idx];
        if item.thumb_requested {
            return;
        }
        item.thumb_requested = true;
        let (id, path, source, tx) = (item.id, item.path.clone(), item.source.clone(), self.tx.clone());
        let open = move || match source {
            Some(img) => Ok(image::DynamicImage::ImageRgba8((*img).clone())),
            None => pipeline::open_image(&path),
        };
        rayon::spawn(move || match open() {
            Ok(img) => {
                let dims = (img.width(), img.height());
                let t = img.thumbnail(THUMB, THUMB).into_rgba8();
                let image = ColorImage::from_rgba_unmultiplied([t.width() as usize, t.height() as usize], t.as_raw());
                tx.send(Msg::Thumb { id, image, dims });
            }
            Err(_) => tx.send(Msg::ThumbFailed),
        });
    }

    fn sync_preview(&mut self) {
        if self.preview.id != self.selected {
            self.preview.reset(self.selected);
            if let Some(item) = self.selected.and_then(|id| self.item(id)) {
                match &item.generated {
                    Some((_, img)) => {
                        let image = ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
                        self.tx.send(Msg::Preview { id: item.id, after: false, frames: Ok(vec![(image, 0.0)]) });
                    }
                    None => spawn_preview_load(item.id, item.path.clone(), false, &self.tx),
                }
            }
        }
        let Some(id) = self.preview.id else { return };
        if !self.preview.after_requested
            && let Some(out) = self.item(id).and_then(|i| i.status.output().map(Path::to_path_buf))
        {
            self.preview.after_requested = true;
            spawn_preview_load(id, out, true, &self.tx);
        }
    }

    /// Edits that apply to item `id`.
    fn edits_for(&self, id: Option<usize>) -> &Edits {
        id.and_then(|id| self.item(id)).and_then(|i| i.edits.as_deref()).unwrap_or(&self.edits)
    }

    /// Stores edited values for item `id` (or the shared edits) and marks affected finished
    /// items for re-processing so the queue reflects the new look.
    fn set_edits(&mut self, id: Option<usize>, edits: Edits) {
        let custom = id.and_then(|id| self.item(id)).is_some_and(|i| i.edits.is_some());
        let target = if custom { id } else { None };
        match target.and_then(|id| self.item_mut(id)) {
            Some(item) => item.edits = Some(Arc::new(edits)),
            None => self.edits = edits,
        }
        let mut reset = Vec::new();
        for item in &mut self.items {
            let affected = match target {
                Some(id) => item.id == id,
                None => item.edits.is_none(),
            };
            if affected && item.status.output().is_some() {
                item.status = Status::Pending;
                item.overwrite = true;
                reset.push(item.id);
            }
        }
        if self.preview.id.is_some_and(|id| reset.contains(&id)) {
            self.preview.after = None;
            self.preview.after_requested = false;
        }
    }

    /// Gives item `id` its own copy of the edits, or returns it to the shared ones.
    fn set_custom(&mut self, id: usize, custom: bool) {
        let before = self.edits_for(Some(id)).clone();
        let changed = before != self.edits;
        let Some(item) = self.items.iter_mut().find(|i| i.id == id) else { return };
        item.edits = custom.then(|| Arc::new(before.clone()));
        if !custom && changed && item.status.output().is_some() {
            item.status = Status::Pending;
            item.overwrite = true;
        }
    }

    /// Keeps the live edit preview in step with the selection, edits and settings.
    fn sync_live(&mut self) {
        let Some(id) = self.selected.filter(|_| self.live_mode) else {
            self.live.stop_ai();
            return;
        };
        if self.live.target != Some(id) {
            let Some(item) = self.item(id) else { return };
            let (path, is_gif, applied, revision) = (item.path.clone(), item.is_gif, item.source.clone(), item.revision);
            self.live.stop_ai();
            self.live.target = Some(id);
            self.live.source = None;
            self.live.ai = None;
            self.live.before = None;
            self.live.after = None;
            self.live.sent = None;
            spawn_live_source(id, revision, path, applied, is_gif, &self.tx);
            return;
        }
        let Some(src) = self.live.source() else { return };
        let (image, full, is_gif) = (src.image.clone(), src.full, src.is_gif);
        let mut edits = self.edits_for(Some(id)).clone();
        // Without the AI preview, each tab shows what its own export gives.
        let redraw_tab = self.tab == Tab::Redraw;
        if redraw_tab && !self.live.with_ai {
            edits.post = Stage::default();
        }
        if self.tab == Tab::Generate {
            edits = Edits::default();
        }
        let item = self.item(id);
        let revision = item.map_or(0, |i| i.revision);
        let show_redraw = redraw_tab || self.live.with_ai && item.is_some_and(|i| self.redraws_on_upscale(i));
        let redrawn = if show_redraw { self.redrawn_for(id) } else { None };
        let redraw_key = redrawn.is_some().then(|| self.redraw_key(id)).flatten();

        // AI preview: rerun (debounced) whenever its inputs change.
        let model = if is_gif { self.settings.gif_model } else { self.settings.model };
        let wanted = (self.live.with_ai && self.has_model(model) && !self.model_busy() && self.tab != Tab::Generate).then(|| AiKey {
            id,
            revision,
            pre: edits.pre.clone(),
            model,
            scale: self.settings.scale,
            smoothing: if is_gif { self.settings.gif_smoothing.sigma() } else { None },
            gpu: self.settings.gpu,
            tile: self.settings.tile,
            tta: self.settings.tta,
            redraw: redraw_key.clone(),
        });
        match &wanted {
            Some(key) if self.live.ai.as_ref().is_none_or(|(k, _)| k != key) && self.live.ai_job.as_ref().is_none_or(|j| &j.key != key) => {
                let since = *self.live.ai_changed.get_or_insert_with(Instant::now);
                let wait = std::time::Duration::from_millis(400).saturating_sub(since.elapsed());
                if wait.is_zero() {
                    self.live.ai_changed = None;
                    self.start_ai_preview(key.clone(), &image, full, redrawn.clone());
                } else {
                    self.tx.ctx.request_repaint_after(wait);
                }
            }
            Some(_) => self.live.ai_changed = None,
            None => self.live.stop_ai(),
        }

        // Use the latest AI result even while a newer one is on its way.
        let ai = wanted
            .as_ref()
            .and(self.live.ai.as_ref())
            .and_then(|(k, r)| r.as_ref().ok().map(|img| (k.clone(), img.clone())))
            
            .filter(|(k, _)| k.id == id && k.revision == revision && k.scale == self.settings.scale && k.redraw == redraw_key);
        let key = RenderKey { id, edits: edits.clone(), scale: self.settings.scale, ai: ai.as_ref().map(|(k, _)| k.clone()), redraw: redraw_key };
        if self.live.sent.as_ref() != Some(&key) {
            self.live.sent = Some(key);
            self.live.generation += 1;
            if let Some(r) = &self.live.renderer {
                let _ = r.send(RenderRequest {
                    id,
                    generation: self.live.generation,
                    source: image,
                    full,
                    scale: self.settings.scale,
                    ai: ai.map(|(_, img)| img),
                    redrawn,
                    edits,
                });
            }
        }
    }

    fn start_ai_preview(&mut self, key: AiKey, image: &Arc<RgbaImage>, full: (u32, u32), redrawn: Option<Arc<RgbaImage>>) {
        let EngineState::Ready(engine) = &self.engine else { return };
        self.live.stop_ai();
        let cancel = Arc::new(AtomicBool::new(false));
        let (engine, settings, tx, image, flag) =
            (engine.clone(), self.settings.clone(), self.tx.clone(), image.clone(), cancel.clone());
        let job_key = key.clone();
        let worker = std::thread::spawn(move || {
            let result = (|| {
                let src_scale = image.width() as f32 / full.0.max(1) as f32;
                let input = match redrawn {
                    Some(r) => (*r).clone(),
                    None => key.pre.apply((*image).clone(), src_scale),
                };
                let up = pipeline::upscale_image(&engine, &input, key.model, &settings, key.smoothing, &flag)?;
                Ok(Arc::new(fit_within(up, LIVE_AI_SIZE)))
            })()
            .map_err(|e: anyhow::Error| format!("{e:#}"));
            tx.send(Msg::AiPreview { key, result });
        });
        self.live.ai_job = Some(AiJob { key: job_key, cancel, worker });
    }

    // --- UI -----------------------------------------------------------------------------------

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("◆").color(theme::accent()).size(22.0));
            ui.label(RichText::new("rimgup").size(20.0).strong());
            ui.label(RichText::new("AI image & GIF upscaler").color(theme::muted()));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (dot, text) = match &self.engine {
                    EngineState::Ready(_) => {
                        let gpu = match self.settings.gpu {
                            Some(id) => self.gpus.iter().find(|g| g.0 == id).map(|g| g.1.clone()),
                            None => self.gpus.first().map(|g| g.1.clone()),
                        };
                        (theme::good(), gpu.unwrap_or_else(|| "Vulkan engine ready".into()))
                    }
                    EngineState::Installing(_) => (theme::warn(), "Installing engine…".into()),
                    EngineState::Missing => (theme::warn(), "Engine not installed".into()),
                    EngineState::Error(_) => (theme::bad(), "Engine error".into()),
                };
                egui::Frame::new()
                    .fill(theme::card_fill())
                    .stroke(Stroke::new(1.0, theme::border()))
                    .corner_radius(theme::round(255))
                    .inner_margin(egui::Margin::symmetric(12, 5))
                    .show(ui, |ui| {
                        // Inherits the right-to-left layout, so the dot is added last to sit on the left.
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(text).size(13.0));
                            ui.label(RichText::new("●").color(dot).size(11.0));
                        });
                    });
                let mut theme = theme::active();
                egui::ComboBox::from_id_salt("theme").width(110.0).selected_text(theme.label()).show_ui(ui, |ui| {
                    for t in theme::Theme::ALL {
                        ui.selectable_value(&mut theme, t, t.label());
                    }
                });
                if theme != theme::active() {
                    theme::apply(ui.ctx(), theme);
                }
            });
        });
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 24.0) / 4.0;
            ui.spacing_mut().button_padding.x = 2.0;
            for (tab, label) in [(Tab::Upscale, "Upscale"), (Tab::Generate, "Generate"), (Tab::Redraw, "Redraw"), (Tab::Adjust, "Adjust")] {
                if segment(ui, label, self.tab == tab, w, 34.0).clicked() && self.tab != tab {
                    self.tab = tab;
                    self.live_mode = tab != Tab::Upscale;
                }
            }
        });
        ui.add_space(2.0);
        egui::Panel::bottom("tab_actions").resizable(false).frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(0, 6))).show(ui, |ui| self.tab_actions(ui));
        match self.tab {
            Tab::Upscale => self.upscale_settings(ui),
            Tab::Generate => self.generate_panel(ui),
            Tab::Redraw => self.redraw_panel(ui),
            Tab::Adjust => self.adjust_panel(ui),
        }
    }

    /// Apply and export buttons for the current tab's own work, pinned below its settings.
    fn tab_actions(&mut self, ui: &mut egui::Ui) {
        let Some(item) = self.selected.and_then(|id| self.item(id)) else {
            hint(ui, "Select an image to apply or export.");
            return;
        };
        let (id, is_gif, applied, steps) = (item.id, item.is_gif, item.has_steps(), item.undo.len());
        let generated = item.generated.is_some();
        let adjusted = !self.edits_for(Some(id)).is_identity();
        let idle = self.job.is_none() && !self.model_busy() && matches!(self.engine, EngineState::Ready(_));
        let (step, name, about, can_apply, can_export) = match self.tab {
            Tab::Upscale => {
                let ok = self.has_model(if is_gif { self.settings.gif_model } else { self.settings.model })
                    && !(self.redraws_on_upscale(item) && self.settings.redraw.missing_prompt());
                let extras: Vec<&str> = [(self.redraws_on_upscale(item), "redraw"), (adjusted, "adjustments")].iter().filter(|e| e.0).map(|e| e.1).collect();
                let about = if extras.is_empty() { "Upscales the current image.".to_string() } else { format!("Upscales with your {}.", extras.join(" and ")) };
                (Step::Upscale, "upscaled", about, ok, ok)
            }
            Tab::Redraw => {
                let ok = !is_gif && self.flux_ready && !self.settings.redraw.missing_prompt();
                let pre = !self.edits_for(Some(id)).pre.is_identity();
                let about = if pre { "Redraw with your \"Before AI\" adjustments, no upscaling." } else { "Redraw only, no upscaling." };
                (Step::Redraw, "redraw", about.to_string(), ok, ok)
            }
            Tab::Adjust => (Step::Adjust, "adjusted", "Adjustments only, no upscaling.".to_string(), adjusted, adjusted || applied),
            Tab::Generate if generated => (Step::Keep, "image", "Saves the current image as it is.".to_string(), false, true),
            Tab::Generate => {
                hint(ui, "New images join the queue. Use the other tabs to work on them.");
                return;
            }
        };
        hint(ui, &if is_gif { format!("{about} GIFs can only be exported.") } else { about });
        ui.horizontal(|ui| {
            let full = ui.available_width();
            let size = vec2(if step == Step::Keep { full } else { (full - 8.0) / 2.0 }, 34.0);
            if step != Step::Keep {
                let apply = ui
                    .add_enabled(idle && can_apply && !is_gif, egui::Button::new(RichText::new("Apply to image").strong()).min_size(size))
                    .on_hover_text("Make the result the current image, so other tabs build on it. Your file is not changed.");
                if apply.clicked() {
                    self.apply(id, step);
                }
            }
            let export = ui
                .add_enabled(idle && can_export, accent_button(&format!("Export {name}…"), size))
                .on_hover_text("Save the result as a new file");
            if export.clicked() {
                self.export(id, step);
            }
        });
        if applied || steps > 0 {
            ui.horizontal(|ui| {
                ui.label(RichText::new("✎ Applied").size(12.5).color(theme::accent_text()));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add_enabled(idle, egui::Button::new("Back to original").small()).clicked() {
                        self.revert(id);
                    }
                    if ui.add_enabled(idle && steps > 0, egui::Button::new("Undo").small()).clicked() {
                        self.undo(id);
                    }
                });
            });
        }
    }

    fn generate_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            section(ui, "TEXT TO IMAGE");
            hint(ui, "FLUX.2 Klein creates an image from your description.");
            ui.add_space(4.0);
            if !self.flux_ready {
                self.flux_card(ui);
                return;
            }
            let busy = self.job.is_some() || self.model_busy();
            let options = &mut self.generate;
            ui.add_enabled_ui(!busy, |ui| {
                let example = "A photo of a red fox in fresh snow at sunrise, soft golden light";
                prompt_box(ui, &mut self.speller, &mut options.spec.prompt, 6, example);
                section(ui, "SHAPE");
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 32.0) / 5.0;
                    ui.spacing_mut().button_padding.x = 2.0;
                    for shape in Shape::ALL {
                        if segment(ui, shape.label(), options.spec.shape == shape, w, 30.0).clicked() {
                            options.spec.shape = shape;
                        }
                    }
                });
                let (w, h) = options.spec.shape.size();
                hint(ui, &format!("{w}×{h}. Upscale it afterwards for a larger image."));
                section(ui, "VARIATION");
                ui.checkbox(&mut options.random_seed, "New seed every time");
                ui.horizontal(|ui| {
                    ui.label("Seed");
                    ui.add_enabled(!options.random_seed, egui::DragValue::new(&mut options.spec.seed));
                });
                ui.horizontal(|ui| {
                    ui.label("Images");
                    ui.add(egui::Slider::new(&mut options.count, 1..=8));
                });
            });
            ui.add_space(8.0);
            if let Some(job) = &self.generate_job {
                ui.add(egui::ProgressBar::new(job.progress).fill(theme::accent()).desired_height(8.0));
                ui.add_space(4.0);
                if ui.button("Cancel").clicked() {
                    job.cancel.store(true, Ordering::Relaxed);
                }
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                return;
            }
            let can_run = !busy && !self.generate.spec.prompt.trim().is_empty() && matches!(self.engine, EngineState::Ready(_));
            let label = match self.generate.count {
                1 => "Generate".to_string(),
                n => format!("Generate {n} images"),
            };
            let size = vec2(ui.available_width(), 38.0);
            if ui.horizontal(|ui| ui.add_enabled(can_run, accent_button(&label, size))).inner.clicked() {
                self.start_generate();
            }
            if let Some(e) = &self.generate_error {
                ui.label(RichText::new(e).color(theme::bad()).size(12.5));
            }
            let made = self.selected.and_then(|id| self.item(id)).and_then(|i| i.generated.as_ref()).map(|(spec, _)| spec.clone());
            if let Some(spec) = made {
                section(ui, "SELECTED IMAGE");
                hint(ui, &format!("{}\nSeed {}", spec.prompt.trim(), spec.seed));
                if ui.add_enabled(!busy, egui::Button::new("Use these settings")).on_hover_text("Copy its prompt, shape and seed").clicked() {
                    self.generate.spec = spec;
                    self.generate.random_seed = false;
                }
            }
            hint(ui, "Images and prompts stay in memory only until you export or upscale.");
        });
    }

    fn redraw_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            section(ui, "GENERATIVE REDRAW");
            hint(ui, "FLUX.2 Klein repaints the image. Great for small or damaged pictures, but it can change faces, text and small details.");
            ui.add_space(4.0);
            if !self.flux_ready {
                self.flux_card(ui);
                return;
            }
            let mut opts = self.settings.redraw.clone();
            let locked = self.job.is_some() || self.model_busy();
            ui.add_enabled_ui(!locked, |ui| {
                ui.scope(|ui| {
                    section(ui, "MODE");
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 8.0) / 2.0;
                        for (mode, label) in [(Mode::Restore, "Restore"), (Mode::Edit, "Edit")] {
                            if segment(ui, label, opts.mode == mode, w, 30.0).clicked() {
                                opts.mode = mode;
                            }
                        }
                    });
                    match opts.mode {
                        Mode::Restore => {
                            hint(ui, "Removes blur, noise and compression damage.");
                            ui.checkbox(&mut opts.keep_colors, "Keep original colours");
                        }
                        Mode::Edit => {
                            hint(ui, "Describe the change.");
                            let example = "Make it golden hour. Keep everything else the same.";
                            prompt_box(ui, &mut self.speller, &mut opts.prompt, 4, example);
                        }
                    }
                    section(ui, "VARIATION");
                    ui.horizontal(|ui| {
                        ui.label("Seed");
                        ui.add(egui::DragValue::new(&mut opts.seed));
                        if ui.button("Next variation").on_hover_text("The same seed always gives the same result").clicked() {
                            opts.seed = opts.seed.wrapping_add(1);
                        }
                    });
                    section(ui, "QUEUE");
                    ui.checkbox(&mut opts.enabled, "Also redraw every image when upscaling");
                });
            });
            if opts != self.settings.redraw {
                self.set_redraw(opts);
            }

            section(ui, "PREVIEW");
            if let Some(job) = &self.redraw_job {
                ui.add(egui::ProgressBar::new(job.progress).fill(theme::accent()).desired_height(8.0));
                ui.add_space(4.0);
                if ui.button("Cancel redraw").clicked() {
                    job.cancel.store(true, Ordering::Relaxed);
                }
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
                return;
            }
            let key = self.selected.and_then(|id| self.redraw_key(id));
            let can_run = key.is_some() && self.job.is_none() && !self.model_busy() && !self.settings.redraw.missing_prompt() && matches!(self.engine, EngineState::Ready(_));
            let size = vec2(ui.available_width(), 34.0);
            // A horizontal row centres the label in the full-width button.
            if ui.horizontal(|ui| ui.add_enabled(can_run, accent_button("Preview redraw", size))).inner.clicked()
                && let Some(key) = &key
            {
                self.live_mode = true;
                self.start_redraw(key.id);
                return;
            }
            let last = key.as_ref().and_then(|k| self.redraws.get(&k.id).filter(|(c, _)| c == k));
            match last {
                Some((_, Ok(_))) => {
                    ui.label(RichText::new("Shown in the preview. Apply it to build on it, or export it.").color(theme::good()).size(12.5));
                }
                Some((_, Err(e))) => {
                    ui.label(RichText::new(e).color(theme::bad()).size(12.5));
                }
                None if self.selected.is_some() && key.is_none() => hint(ui, "GIFs can't be redrawn."),
                None => hint(ui, "Try it here first. Apply and Export reuse what you previewed."),
            }
            hint(ui, "Works at about 1 megapixel, so large, detailed photos lose real detail. Prompts and previews stay in memory only.");
        });
    }

    /// Offers the redraw model download.
    fn flux_card(&mut self, ui: &mut egui::Ui) {
        theme::card().stroke(Stroke::new(1.0, theme::accent_dim())).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Set up the image model").strong().size(15.0));
            let gb = redraw::download_bytes() as f64 / 1e9;
            ui.label(RichText::new(format!("One-time {gb:.1} GB download into ~/.local/share/rimgup. Needs roughly 8 GB of VRAM.")).color(theme::muted()));
            if let Some((p, cancel)) = &self.flux_download {
                ui.add(egui::ProgressBar::new(*p).fill(theme::accent()).show_percentage());
                let stopping = cancel.load(Ordering::Relaxed);
                if ui.add_enabled(!stopping, egui::Button::new("Cancel")).on_hover_text("You can resume later").clicked() {
                    cancel.store(true, Ordering::Relaxed);
                }
                return;
            }
            if let Some(e) = &self.flux_error {
                ui.label(RichText::new(e).color(theme::bad()));
            }
            if ui.add(accent_button("Download", vec2(150.0, 34.0))).clicked() {
                self.install_flux();
            }
        });
    }

    fn adjust_panel(&mut self, ui: &mut egui::Ui) {
        let sel = self.selected.filter(|id| self.item(*id).is_some());
        let custom = sel.and_then(|id| self.item(id)).is_some_and(|i| i.edits.is_some());
        // An apply resets the edits it used, so they can't change while it runs.
        let locked = self.job.as_ref().is_some_and(|j| j.single.is_some());
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            if locked {
                ui.disable();
            }
            section(ui, "APPLY TO");
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 8.0) / 2.0;
                if segment(ui, "All images", !custom, w, 30.0).clicked()
                    && custom
                    && let Some(id) = sel
                {
                    self.set_custom(id, false);
                }
                let resp = ui.add_enabled_ui(sel.is_some(), |ui| segment(ui, "This image", custom, w, 30.0)).inner;
                if resp.clicked()
                    && !custom
                    && let Some(id) = sel
                {
                    self.set_custom(id, true);
                }
            });
            let shared_users = self.items.iter().filter(|i| i.edits.is_none()).count();
            hint(
                ui,
                &if custom {
                    "Editing this image only. \"All images\" drops its own edits.".to_string()
                } else {
                    format!("Shared edits for {shared_users} image(s) without their own.")
                },
            );

            section(ui, "STAGE");
            ui.horizontal(|ui| {
                let w = (ui.available_width() - 8.0) / 2.0;
                for (post, label) in [(false, "Before AI"), (true, "After AI")] {
                    let e = self.edits_for(sel);
                    let active = !if post { &e.post } else { &e.pre }.is_identity();
                    let text = if active { format!("{label}  ●") } else { label.to_string() };
                    if segment(ui, &text, self.edit_after_ai == post, w, 30.0).clicked() {
                        self.edit_after_ai = post;
                        self.curve_drag = None;
                    }
                }
            });
            hint(
                ui,
                if self.edit_after_ai {
                    "Applied to the upscaled result: final curves, colour and sharpening."
                } else {
                    "Applied to the source before the AI sees it: clean up noise, fix levels, rotate."
                },
            );

            let original = self.edits_for(sel).clone();
            let mut edits = original.clone();
            let post = self.edit_after_ai;
            let histograms = self.live.source().map(|s| *s.histograms);
            let auto_source: Option<Arc<RgbaImage>> = if post {
                self.live.ai.as_ref().and_then(|(_, r)| r.as_ref().ok().cloned())
            } else {
                None
            }
            .or_else(|| self.live.source().map(|s| s.image.clone()));
            let looks_source = self.live.source().filter(|_| sel.is_some()).map(|s| s.image.clone());
            // While another image loads, the previous thumbnails stay.
            if looks_source.is_some() || sel.is_none() || self.looks.styles.is_empty() {
                self.looks.update(ui.ctx(), looks_source.as_ref());
            }
            let s = if post { &mut edits.post } else { &mut edits.pre };
            let d = Stage::default();

            let plain = Style::Original.applied_to(s);
            if tool_section(ui, "Styles", *s != plain, |ui| {
                let active = Style::ALL.iter().position(|style| style.applied_to(s) == *s);
                let names = Style::ALL.map(|style| (style.label(), ""));
                if let Some(i) = look_grid(ui, &names, &self.looks.styles, active) {
                    *s = Style::ALL[i].applied_to(s);
                }
                hint(ui, "A style sets the colour, tone, curve and detail controls below. Fine-tune them afterwards.");
            }) {
                *s = plain;
            }

            if tool_section(ui, "Colour tone", s.tone != ColorTone::None, |ui| {
                let active = ColorTone::ALL.iter().position(|t| *t == s.tone);
                let names = ColorTone::ALL.map(|t| (t.label(), t.description()));
                if let Some(i) = look_grid(ui, &names, &self.looks.tones, active) {
                    s.tone = ColorTone::ALL[i];
                }
                ui.add_enabled_ui(s.tone != ColorTone::None, |ui| {
                    slider(ui, "Strength", &mut s.tone_amount, 0.0..=100.0, d.tone_amount, 0, "%");
                });
            }) {
                (s.tone, s.tone_amount) = (d.tone, d.tone_amount);
            }

            if !post && tool_section(ui, "Transform", s.has_transform(), |ui| {
                ui.horizontal(|ui| {
                    if ui.button("⟲ 90°").on_hover_text("Rotate left").clicked() {
                        s.rotate = (s.rotate + 3) % 4;
                    }
                    if ui.button("⟳ 90°").on_hover_text("Rotate right").clicked() {
                        s.rotate = (s.rotate + 1) % 4;
                    }
                    ui.toggle_value(&mut s.flip_h, "⇔").on_hover_text("Flip left to right");
                    ui.toggle_value(&mut s.flip_v, "⇕").on_hover_text("Flip top to bottom");
                });
            }) {
                (s.rotate, s.flip_h, s.flip_v) = (0, false, false);
            }

            if tool_section(ui, "Denoise", s.denoise > 0.0 || s.denoise_color > 0.0, |ui| {
                slider(ui, "Luminance", &mut s.denoise, 0.0..=100.0, d.denoise, 0, "");
                slider(ui, "Colour", &mut s.denoise_color, 0.0..=100.0, d.denoise_color, 0, "");
                slider(ui, "Keep detail", &mut s.denoise_detail, 0.0..=100.0, d.denoise_detail, 0, "");
            }) {
                (s.denoise, s.denoise_color, s.denoise_detail) = (d.denoise, d.denoise_color, d.denoise_detail);
            }

            let levels_changed = s.black != d.black || s.white != d.white || s.gamma != d.gamma;
            if tool_section(ui, "Levels", levels_changed, |ui| {
                let (mut black, mut white) = (s.black * 255.0, s.white * 255.0);
                slider(ui, "Black point", &mut black, 0.0..=254.0, 0.0, 0, "");
                slider(ui, "White point", &mut white, 1.0..=255.0, 255.0, 0, "");
                slider(ui, "Midtones", &mut s.gamma, 0.2..=5.0, d.gamma, 2, "");
                s.black = black.min(white - 1.0) / 255.0;
                s.white = white.max(black + 1.0) / 255.0;
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(auto_source.is_some(), egui::Button::new("Auto levels"))
                        .on_hover_text("Stretch the darkest and brightest 0.1% to black and white")
                        .clicked()
                        && let Some(img) = &auto_source
                    {
                        (s.black, s.white) = adjust::auto_levels(img);
                    }
                });
            }) {
                (s.black, s.white, s.gamma) = (d.black, d.white, d.gamma);
            }

            let tone_changed = s.exposure != 0.0 || s.contrast != 0.0 || s.highlights != 0.0 || s.shadows != 0.0;
            if tool_section(ui, "Tone", tone_changed, |ui| {
                slider(ui, "Exposure", &mut s.exposure, -3.0..=3.0, 0.0, 2, " EV");
                slider(ui, "Contrast", &mut s.contrast, -100.0..=100.0, 0.0, 0, "");
                slider(ui, "Highlights", &mut s.highlights, -100.0..=100.0, 0.0, 0, "");
                slider(ui, "Shadows", &mut s.shadows, -100.0..=100.0, 0.0, 0, "");
            }) {
                (s.exposure, s.contrast, s.highlights, s.shadows) = (0.0, 0.0, 0.0, 0.0);
            }

            let colour_changed = s.temperature != 0.0 || s.tint != 0.0 || s.saturation != 0.0 || s.vibrance != 0.0 || s.hue != 0.0;
            if tool_section(ui, "Colour", colour_changed, |ui| {
                slider(ui, "Temperature", &mut s.temperature, -100.0..=100.0, 0.0, 0, "");
                slider(ui, "Tint", &mut s.tint, -100.0..=100.0, 0.0, 0, "");
                slider(ui, "Saturation", &mut s.saturation, -100.0..=100.0, 0.0, 0, "");
                slider(ui, "Vibrance", &mut s.vibrance, -100.0..=100.0, 0.0, 0, "");
                slider(ui, "Hue", &mut s.hue, -180.0..=180.0, 0.0, 0, "°");
            }) {
                (s.temperature, s.tint, s.saturation, s.vibrance, s.hue) = (0.0, 0.0, 0.0, 0.0, 0.0);
            }

            let channel = self.curve_channel;
            let mut new_channel = channel;
            if tool_section(ui, "Curves", !s.curves.is_identity(), |ui| {
                ui.horizontal(|ui| {
                    for c in Channel::ALL {
                        let modified = !adjust::is_identity_curve(s.curves.get(c));
                        let text = RichText::new(if modified { format!("{}•", c.label()) } else { c.label().to_string() })
                            .color(channel_color(c));
                        if ui.selectable_label(channel == c, text).clicked() {
                            new_channel = c;
                        }
                    }
                });
                let hist = histograms.as_ref().map(|h| &h[channel as usize]);
                curve_editor(ui, s.curves.get_mut(channel), hist, channel_color(channel), &mut self.curve_drag);
                ui.horizontal(|ui| {
                    hint(ui, "Click to add · drag · right-click removes");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Reset channel").clicked() {
                            *s.curves.get_mut(channel) = adjust::Curves::default().get(channel).clone();
                        }
                    });
                });
            }) {
                s.curves = adjust::Curves::default();
            }
            if new_channel != channel {
                self.curve_channel = new_channel;
                self.curve_drag = None;
            }

            if tool_section(ui, "Detail", s.clarity != 0.0 || s.sharpen > 0.0, |ui| {
                slider(ui, "Clarity", &mut s.clarity, -100.0..=100.0, 0.0, 0, "");
                ui.add_space(4.0);
                ui.label(RichText::new("Unsharp mask").size(12.5).strong());
                slider(ui, "Amount", &mut s.sharpen, 0.0..=300.0, 0.0, 0, "%");
                slider(ui, "Radius", &mut s.sharpen_radius, 0.3..=5.0, d.sharpen_radius, 1, " px");
                slider(ui, "Threshold", &mut s.sharpen_threshold, 0.0..=32.0, d.sharpen_threshold, 0, "");
                hint(ui, "Radius is in pixels of the image this stage works on (the upscaled one, after AI).");
            }) {
                (s.clarity, s.sharpen, s.sharpen_radius, s.sharpen_threshold) = (0.0, 0.0, d.sharpen_radius, d.sharpen_threshold);
            }

            ui.add_space(10.0);
            let (stage_identity, all_identity) = (s.is_identity(), edits.is_identity());
            let (mut reset_stage, mut reset_all) = (false, false);
            ui.horizontal(|ui| {
                reset_stage = ui.add_enabled(!stage_identity, egui::Button::new("Reset stage")).clicked();
                reset_all = ui.add_enabled(!all_identity, egui::Button::new("Reset all")).clicked();
            });
            if reset_all {
                edits = Edits::default();
            } else if reset_stage {
                *if post { &mut edits.post } else { &mut edits.pre } = Stage::default();
            }
            hint(ui, "Double-click a slider's name to reset it. Edits stay in memory only and are never saved to disk.");

            if edits != original {
                self.set_edits(sel, edits);
            }
        });
    }

    fn upscale_settings(&mut self, ui: &mut egui::Ui) {
        let locked = self.job.is_some();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_enabled_ui(!locked, |ui| {
                section(ui, "MODEL");
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 8.0) / 2.0;
                    for (gif, label) in [(false, "Images"), (true, "GIFs")] {
                        let sel = self.editing_gif_model == gif;
                        let btn = egui::Button::new(RichText::new(label).strong())
                            .min_size(vec2(w, 30.0))
                            .fill(if sel { theme::card_hover() } else { theme::panel() })
                            .stroke(Stroke::new(1.0, if sel { theme::accent() } else { theme::border() }));
                        if ui.add(btn).clicked() {
                            self.editing_gif_model = gif;
                        }
                    }
                });
                hint(
                    ui,
                    if self.editing_gif_model {
                        "Model used for animated GIFs."
                    } else {
                        "Model used for JPG, PNG, WebP and other stills."
                    },
                );
                let current = if self.editing_gif_model { self.settings.gif_model } else { self.settings.model };
                for model in Model::ALL {
                    let selected = current == model;
                    let installed = self.has_model(model);
                    let downloading = self.model_downloads.get(&model).copied();
                    let frame = egui::Frame::new()
                        .fill(if selected { theme::accent_dim() } else { theme::card_fill() })
                        .stroke(Stroke::new(1.0, if selected { theme::accent() } else { theme::border() }))
                        .corner_radius(theme::round(9))
                        .inner_margin(egui::Margin::symmetric(11, 7));
                    let resp = frame
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(model.label()).strong());
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if let Some(p) = downloading {
                                        ui.label(RichText::new(format!("{:.0}%", p * 100.0)).size(11.5).color(theme::accent()));
                                        ui.add(egui::Spinner::new().size(12.0));
                                    } else if !installed && let Some(extra) = model.extra() {
                                        ui.label(RichText::new(format!("⬇ {} MB", extra.size_mb)).size(11.5).color(theme::muted()));
                                    }
                                });
                            });
                            ui.label(RichText::new(model.description()).color(theme::muted()).size(12.0).line_height(theme::line_height(12.0)));
                        })
                        .response
                        .interact(Sense::click())
                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                    if resp.clicked() {
                        if self.editing_gif_model {
                            self.settings.gif_model = model;
                        } else {
                            self.settings.model = model;
                        }
                        if !installed {
                            self.download_model(model);
                        }
                    }
                }
                if let Some(e) = &self.model_error {
                    ui.label(RichText::new(e).color(theme::bad()).size(12.0));
                }
                hint(ui, "Extra models are from the Upscayl project; Remacri and UltraSharp are licensed for non-commercial use.");

                section(ui, "SCALE");
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 16.0) / 3.0;
                    for s in [2, 3, 4] {
                        let sel = self.settings.scale == s;
                        let btn = egui::Button::new(RichText::new(format!("{s}×")).strong().size(15.0).color(if sel { theme::on_accent() } else { theme::text() }))
                            .min_size(vec2(w, 36.0))
                            .fill(if sel { theme::accent() } else { theme::card_fill() })
                            .stroke(Stroke::new(1.0, if sel { theme::accent() } else { theme::border() }));
                        if ui.add(btn).clicked() {
                            self.settings.scale = s;
                        }
                    }
                });
                if self.settings.scale != 4 && current != Model::AnimeFast {
                    hint(ui, "Runs at 4× then downsamples with Lanczos for the sharpest result.");
                }

                section(ui, "OUTPUT");
                egui::ComboBox::from_id_salt("format")
                    .width(ui.available_width())
                    .selected_text(self.settings.format.label())
                    .show_ui(ui, |ui| {
                        for f in OutFormat::ALL {
                            ui.selectable_value(&mut self.settings.format, f, f.label());
                        }
                    });
                ui.horizontal(|ui| {
                    ui.label("GIFs as");
                    egui::ComboBox::from_id_salt("anim")
                        .width(ui.available_width())
                        .selected_text(self.settings.anim_format.label())
                        .show_ui(ui, |ui| {
                            for f in AnimFormat::ALL {
                                ui.selectable_value(&mut self.settings.anim_format, f, f.label());
                            }
                        });
                });
                if self.settings.anim_format == AnimFormat::Webp {
                    ui.horizontal(|ui| {
                        ui.label("WebP quality");
                        ui.spacing_mut().slider_width = ui.available_width() - 56.0;
                        ui.add(egui::Slider::new(&mut self.settings.webp_quality, 50..=100));
                    });
                } else {
                    hint(ui, "GIF is limited to 256 colours; WebP keeps full colour.");
                }
                ui.horizontal(|ui| {
                    ui.label("GIF smoothing");
                    for sm in Smoothing::ALL {
                        ui.selectable_value(&mut self.settings.gif_smoothing, sm, sm.label());
                    }
                });
                hint(ui, "Removes GIF dither patterns before upscaling so they aren't sharpened into noise.");
                if matches!(self.settings.format, OutFormat::Jpeg | OutFormat::Auto) {
                    ui.horizontal(|ui| {
                        ui.label("JPEG quality");
                        ui.spacing_mut().slider_width = ui.available_width() - 56.0;
                        ui.add(egui::Slider::new(&mut self.settings.jpeg_quality, 50..=100));
                    });
                }
                ui.add_space(4.0);
                let mut next_to_source = self.settings.out_dir.is_none();
                if ui.radio_value(&mut next_to_source, true, "Save next to originals").clicked() {
                    self.settings.out_dir = None;
                }
                if ui.radio_value(&mut next_to_source, false, "Save to folder").clicked() && self.settings.out_dir.is_none() {
                    self.settings.out_dir = rfd::FileDialog::new().pick_folder();
                }
                if let Some(dir) = self.settings.out_dir.clone() {
                    theme::card().inner_margin(egui::Margin::symmetric(10, 6)).show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.add(egui::Label::new(RichText::new(dir.display().to_string()).size(12.5)).truncate())
                                .on_hover_text(dir.display().to_string());
                        });
                        if ui.small_button("Change…").clicked()
                            && let Some(d) = rfd::FileDialog::new().set_directory(&dir).pick_folder()
                        {
                            self.settings.out_dir = Some(d);
                        }
                    });
                }
                hint(ui, &format!("Files are named  name{}_x{}.ext", self.settings.redraw.suffix(), self.settings.scale));

                section(ui, "ADVANCED");
                let combo_w = ui.available_width() - 88.0;
                egui::Grid::new("advanced").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
                    ui.label("GPU");
                    let current = match self.settings.gpu {
                        None => "Auto".to_string(),
                        Some(id) => self.gpus.iter().find(|g| g.0 == id).map_or(format!("GPU {id}"), |g| g.1.clone()),
                    };
                    egui::ComboBox::from_id_salt("gpu").width(combo_w).truncate().selected_text(current).show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.settings.gpu, None, "Auto");
                        for (id, name) in &self.gpus {
                            ui.selectable_value(&mut self.settings.gpu, Some(*id), name);
                        }
                    });
                    ui.end_row();
                    ui.label("Tile size");
                    let label = |t: u32| if t == 0 { "Auto".to_string() } else { t.to_string() };
                    egui::ComboBox::from_id_salt("tile").width(combo_w).selected_text(label(self.settings.tile)).show_ui(ui, |ui| {
                        for t in [0, 512, 256, 128, 64] {
                            ui.selectable_value(&mut self.settings.tile, t, label(t));
                        }
                    });
                    ui.end_row();
                });
                hint(ui, "Lower the tile size if you run out of VRAM.");
                ui.checkbox(&mut self.settings.tta, "TTA mode (slightly better, ~8× slower)");
                ui.checkbox(&mut self.settings.skip_existing, "Skip files already upscaled");
            });
        });
    }

    fn engine_banner(&mut self, ui: &mut egui::Ui) {
        let state = match &self.engine {
            EngineState::Ready(_) => return,
            EngineState::Missing => None,
            EngineState::Installing(p) => Some(Ok(*p)),
            EngineState::Error(e) => Some(Err(e.clone())),
        };
        theme::card().stroke(Stroke::new(1.0, theme::accent_dim())).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Set up the upscaling engine").strong().size(15.0));
            ui.label(
                RichText::new(
                    "rimgup uses Real-ESRGAN (ncnn-vulkan), which runs on your GPU through Vulkan. \
                     It is a one-time ~47 MB download into ~/.local/share/rimgup.",
                )
                .color(theme::muted()),
            );
            match state {
                Some(Ok(p)) => {
                    ui.add(egui::ProgressBar::new(p).fill(theme::accent()).show_percentage().desired_height(8.0));
                }
                other => {
                    if let Some(Err(e)) = other {
                        ui.label(RichText::new(e).color(theme::bad()));
                    }
                    if ui.add(accent_button("Download engine", vec2(170.0, 34.0))).clicked() {
                        self.install_engine();
                    }
                }
            }
        });
        ui.add_space(8.0);
    }

    fn queue_panel(&mut self, ui: &mut egui::Ui) {
        self.engine_banner(ui);
        ui.horizontal(|ui| {
            if ui.button("＋ Add files").clicked()
                && let Some(files) = rfd::FileDialog::new().add_filter("Images", IMAGE_EXTS).pick_files()
            {
                self.add_paths(files);
            }
            if ui.button("📁 Add folder").clicked()
                && let Some(dirs) = rfd::FileDialog::new().pick_folders()
            {
                self.add_paths(dirs);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.add_enabled(!self.items.is_empty(), egui::Button::new("Clear")).clicked() {
                    self.remove(|_| true);
                }
                let finished = self.items.iter().any(|i| i.status.output().is_some());
                if ui.add_enabled(finished, egui::Button::new("Clear done")).on_hover_text("Remove finished images from the queue").clicked() {
                    self.remove(|i| i.status.output().is_some());
                }
                if self.scanning > 0 {
                    ui.add(egui::Spinner::new());
                    ui.label(RichText::new("Scanning…").color(theme::muted()));
                }
            });
        });
        ui.add_space(4.0);

        if self.items.is_empty() {
            self.drop_zone(ui);
            return;
        }

        let row_h = 58.0;
        let n = self.items.len();
        let mut clicked = None;
        let mut action: Option<(usize, RowAction)> = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, row_h, n, |ui, range| {
            for idx in range {
                self.request_thumb(idx);
                let item = &self.items[idx];
                let selected = self.selected == Some(item.id);
                let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), row_h - 6.0), Sense::click());
                let fill = if selected {
                    theme::accent_dim()
                } else if resp.hovered() {
                    theme::card_hover()
                } else {
                    theme::card_fill()
                };
                let p = ui.painter();
                p.rect(rect, theme::round(9), fill, Stroke::new(1.0, if selected { theme::accent() } else { theme::border() }), StrokeKind::Inside);
                row_contents(ui, rect, item);
                if resp.clicked() {
                    clicked = Some(item.id);
                }
                let resp = match &item.status {
                    Status::Failed(e) => resp.on_hover_text(e),
                    _ => resp,
                };
                let id = item.id;
                let has_out = item.status.output().is_some();
                let has_own = item.edits.is_some();
                let has_file = item.generated.is_none();
                let can_paste = self.edit_clipboard.is_some();
                resp.context_menu(|ui| {
                    if ui.add_enabled(has_out, egui::Button::new("Open result")).clicked() {
                        action = Some((id, RowAction::OpenOutput));
                    }
                    if ui.add_enabled(has_out, egui::Button::new("Show result in folder")).clicked() {
                        action = Some((id, RowAction::ShowFolder));
                    }
                    if ui.add_enabled(has_file, egui::Button::new("Open original")).clicked() {
                        action = Some((id, RowAction::OpenInput));
                    }
                    ui.separator();
                    if ui.button("Copy edits").clicked() {
                        action = Some((id, RowAction::CopyEdits));
                    }
                    if ui.add_enabled(can_paste, egui::Button::new("Paste edits")).clicked() {
                        action = Some((id, RowAction::PasteEdits));
                    }
                    if ui.add_enabled(has_own, egui::Button::new("Use shared edits")).clicked() {
                        action = Some((id, RowAction::DropEdits));
                    }
                    ui.separator();
                    if ui.button("Remove from queue").clicked() {
                        action = Some((id, RowAction::Remove));
                    }
                });
                ui.add_space(6.0);
            }
        });
        if let Some(id) = clicked {
            self.selected = Some(id);
        }
        if let Some((id, act)) = action {
            let Some(item) = self.item(id) else { return };
            match act {
                RowAction::OpenOutput => item.status.output().map(open_path).unwrap_or(()),
                RowAction::ShowFolder => item.status.output().and_then(Path::parent).map(open_path).unwrap_or(()),
                RowAction::OpenInput => open_path(&item.path.clone()),
                RowAction::Remove => self.remove(|i| i.id == id),
                RowAction::CopyEdits => self.edit_clipboard = Some(self.edits_for(Some(id)).clone()),
                RowAction::PasteEdits => {
                    if let Some(edits) = self.edit_clipboard.clone() {
                        self.set_custom(id, true);
                        self.set_edits(Some(id), edits);
                    }
                }
                RowAction::DropEdits => self.set_custom(id, false),
            }
        }
    }

    fn drop_zone(&self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap().shrink(4.0);
        ui.allocate_rect(rect, Sense::hover());
        let hovering = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
        let p = ui.painter();
        p.rect(
            rect,
            theme::round(14),
            if hovering { theme::accent_dim().gamma_multiply(0.5) } else { theme::bg() },
            Stroke::new(1.5, if hovering { theme::accent() } else { theme::border() }),
            StrokeKind::Inside,
        );
        let c = rect.center();
        p.text(c - vec2(0.0, 34.0), egui::Align2::CENTER_CENTER, "⇪", egui::FontId::proportional(40.0), theme::accent());
        p.text(c + vec2(0.0, 14.0), egui::Align2::CENTER_CENTER, "Drop images, GIFs or folders here", egui::FontId::proportional(18.0), theme::text());
        p.text(
            c + vec2(0.0, 40.0),
            egui::Align2::CENTER_CENTER,
            "JPG · PNG · WebP · GIF · BMP · TIFF",
            egui::FontId::proportional(13.0),
            theme::muted(),
        );
    }

    fn preview_panel(&mut self, ui: &mut egui::Ui) {
        let Some(item) = self.preview.id.and_then(|id| self.item(id)) else {
            ui.centered_and_justified(|ui| ui.label(RichText::new("Select an image to preview").color(theme::muted())));
            return;
        };
        let name = item.name.clone();
        let dims = item.dims;
        let status = item.status.clone();
        let input = item.path.clone();
        let is_gif = item.is_gif;
        let before_label = if self.tab == Tab::Generate || item.has_steps() { "Current" } else { "Original" };
        let has_file = item.generated.is_none();

        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                for (live, label) in [(true, "Live edit"), (false, "Result")] {
                    if ui.selectable_label(self.live_mode == live, label).clicked() {
                        self.live_mode = live;
                    }
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.add(egui::Label::new(RichText::new(&name).strong().size(15.0)).truncate());
                });
            });
        });
        let mut info = String::new();
        if let Some((w, h)) = dims {
            info = format!("{w}×{h}");
        }
        if let Status::Done { size, .. } = &status {
            info = format!("{info}  →  {}×{}", size.0, size.1);
        }
        if self.live_mode && is_gif {
            info.push_str("  ·  editing shows the first frame");
        }
        ui.label(RichText::new(info).color(theme::muted()));

        let bottom_h = 44.0;
        let avail = ui.available_size() - vec2(0.0, bottom_h);
        let (rect, resp) = ui.allocate_exact_size(avail.max(vec2(10.0, 10.0)), Sense::click_and_drag());
        ui.painter().rect_filled(rect, theme::round(10), theme::bg());
        if self.live_mode {
            let live = &self.live;
            let before = match &live.source {
                Some(Err(e)) => Some(Err(e.as_str())),
                _ => live.before.as_ref().map(Ok),
            };
            let with_ai = live.sent.as_ref().is_some_and(|k| k.ai.is_some());
            let redrawn = live.sent.as_ref().is_some_and(|k| k.redraw.is_some());
            let after_label = match (redrawn, self.tab) {
                (true, _) => "Redrawn",
                (false, Tab::Redraw) => "Not redrawn yet",
                (false, _) => "Edited",
            };
            let after_label = if with_ai { format!("{after_label} · AI {}×", self.settings.scale) } else { after_label.to_string() };
            let painter = draw_compare(ui, rect, &resp, &mut self.preview.view, before, live.after.as_ref().filter(|_| self.tab != Tab::Generate), (before_label, &after_label), false);
            if let Some(painter) = painter {
                let mut status = Vec::new();
                if self.redraw_job.as_ref().is_some_and(|j| Some(j.key.id) == live.target) {
                    status.push("Redrawing…".to_string());
                } else if live.ai_job.is_some() {
                    status.push("Running AI preview…".to_string());
                } else if live.rendering() {
                    status.push("Rendering…".to_string());
                }
                if let Some((_, Err(e))) = &live.ai
                    && live.with_ai
                {
                    status.push(format!("AI preview failed: {e}"));
                }
                if let Some(text) = status.first() {
                    chip(&painter, pos2(rect.left() + 16.0, rect.bottom() - 34.0), text, false);
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
                }
            }
        } else {
            let pv = &mut self.preview;
            let after = match &pv.after {
                Some(Ok(a)) => Some(a),
                _ => None,
            };
            let loading_after = pv.after_requested && pv.after.is_none();
            let before = pv.before.as_ref().map(|r| r.as_ref().map_err(String::as_str));
            if let Some(painter) = draw_compare(ui, rect, &resp, &mut pv.view, before, after, ("Before", "After"), loading_after)
                && let Some(Err(e)) = &pv.after
            {
                chip(&painter, pos2(rect.right() - 16.0, rect.top() + 16.0), &format!("Can't load result: {e}"), true);
            }
        }

        ui.horizontal(|ui| {
            if self.live_mode && self.tab == Tab::Generate {
                // Nothing to preview: this tab shows the image as it is.
            } else if self.live_mode {
                let model = if is_gif { self.settings.gif_model } else { self.settings.model };
                let ready = matches!(self.engine, EngineState::Ready(_));
                ui.add_enabled(ready, egui::Checkbox::new(&mut self.live.with_ai, format!("Preview with AI ({})", model.label())))
                    .on_hover_text("Runs the model on a preview-sized copy so after-AI edits show on real output. Nothing is saved.");
                if self.live.with_ai && !self.has_model(model) {
                    if self.model_downloads.contains_key(&model) {
                        ui.add(egui::Spinner::new());
                    } else if ui.small_button("Download model").clicked() {
                        self.download_model(model);
                    }
                }
            } else if let Some(out) = status.output() {
                let out = out.to_path_buf();
                if ui.button("Open result").clicked() {
                    open_path(&out);
                }
                if ui.button("Show in folder").clicked()
                    && let Some(dir) = out.parent()
                {
                    open_path(dir);
                }
            } else if has_file && ui.button("Open original").clicked() {
                open_path(&input);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let view = &mut self.preview.view;
                if view.zoom > 1.01 {
                    if ui.small_button("Reset zoom").clicked() {
                        *view = View { split: view.split, ..View::default() };
                    }
                    ui.label(RichText::new(format!("{:.0}%", view.zoom * 100.0)).color(theme::muted()));
                } else {
                    // Only when it fits next to the other controls.
                    let text = "Scroll to zoom · drag to pan";
                    let width = ui.painter().layout_no_wrap(text.into(), egui::FontId::proportional(12.0), theme::muted()).size().x;
                    if width < ui.available_width() {
                        ui.label(RichText::new(text).color(theme::muted()).size(12.0));
                    }
                }
            });
        });
    }

    fn bottom_bar(&mut self, ui: &mut egui::Ui) {
        let ready = matches!(self.engine, EngineState::Ready(_));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let pending = self.items.iter().filter(|i| matches!(i.status, Status::Pending | Status::Failed(_))).count();
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.job.is_some() {
                    let btn = egui::Button::new(RichText::new("Cancel").strong())
                        .min_size(vec2(130.0, 38.0))
                        .fill(theme::bad().gamma_multiply(0.35))
                        .stroke(Stroke::new(1.0, theme::bad()));
                    if ui.add(btn).clicked()
                        && let Some(job) = &self.job
                    {
                        job.cancel.store(true, Ordering::Relaxed);
                    }
                } else {
                    let label = match pending {
                        0 => "Upscale".to_string(),
                        1 => "Upscale 1 image".to_string(),
                        n => format!("Upscale {n} images"),
                    };
                    let missing = self.missing_models();
                    let downloading = missing.iter().any(|m| self.model_downloads.contains_key(m));
                    let label = if downloading { "Downloading model…".to_string() } else { label };
                    let needs_prompt = self.settings.redraw.enabled
                        && self.settings.redraw.missing_prompt()
                        && self.items.iter().any(|i| self.redraws_on_upscale(i) && matches!(i.status, Status::Pending | Status::Failed(_)));
                    let label = if needs_prompt { "Enter an edit first".to_string() } else { label };
                    let ready = ready && !needs_prompt && !self.model_busy();
                    let resp = ui.add_enabled(ready && pending > 0 && !downloading, accent_button(&label, vec2(190.0, 38.0)));
                    if resp.clicked() {
                        if missing.is_empty() {
                            self.start();
                        } else {
                            for m in missing {
                                self.download_model(m);
                            }
                        }
                    }
                }
                ui.add_space(8.0);

                ui.with_layout(Layout::top_down(Align::Min), |ui| {
                    if let Some(job) = &self.job {
                        let total = job.ids.len().max(1) as f32;
                        let progress: f32 =
                            self.items.iter().filter(|i| job.ids.contains(&i.id)).map(|i| i.status.progress()).sum::<f32>() / total;
                        let done = self.count(&job.ids, |s| s.output().is_some() || matches!(s, Status::Failed(_)));
                        let elapsed = job.started.elapsed().as_secs_f32();
                        let eta = if progress > 0.02 {
                            format!(" · about {} left", fmt_secs(elapsed / progress - elapsed))
                        } else {
                            String::new()
                        };
                        ui.label(format!("{done} / {} processed · {}{eta}", job.ids.len(), fmt_secs(elapsed)));
                        ui.add(egui::ProgressBar::new(progress).fill(theme::accent()).desired_height(8.0).desired_width(ui.available_width()));
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
                    } else if let Some((text, color)) = &self.notice {
                        ui.add_space(8.0);
                        ui.label(RichText::new(text).color(*color));
                    } else {
                        ui.add_space(8.0);
                        let total = self.items.len();
                        let done = self.items.iter().filter(|i| i.status.output().is_some()).count();
                        ui.label(RichText::new(format!("{total} in queue · {done} done · {pending} to go")).color(theme::muted()));
                    }
                });
            });
        });
        ui.add_space(4.0);
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_messages(&ctx);

        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if !dropped.is_empty() {
            self.add_paths(dropped);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Delete))
            && !ctx.egui_wants_keyboard_input()
            && self.discard.is_none()
            && let Some(id) = self.selected
        {
            self.remove(|i| i.id == id);
        }
        self.sync_preview();
        self.sync_live();

        let pad = |x: i8, y: i8| egui::Frame::new().fill(theme::panel()).inner_margin(egui::Margin::symmetric(x, y));
        egui::Panel::top("header")
            .frame(pad(16, 10).stroke(Stroke::new(1.0, theme::border())))
            .show(ui, |ui| self.header(ui));
        egui::Panel::bottom("status")
            .frame(pad(16, 8).stroke(Stroke::new(1.0, theme::border())))
            .show(ui, |ui| self.bottom_bar(ui));
        egui::Panel::left("settings")
            .resizable(true)
            .default_size(360.0)
            .size_range(300.0..=720.0)
            .frame(pad(14, 8))
            .show(ui, |ui| {
                // Lay the contents out in exactly the panel's space. Otherwise a row that is a
                // little too wide makes the panel grow on every frame.
                let rect = ui.available_rect_before_wrap();
                ui.allocate_rect(rect, Sense::hover());
                self.settings_panel(&mut ui.new_child(egui::UiBuilder::new().max_rect(rect)));
            });
        egui::Panel::right("preview")
            .resizable(true)
            .default_size(480.0)
            .size_range(320.0..=900.0)
            .frame(pad(14, 12))
            .show(ui, |ui| self.preview_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::bg()).inner_margin(egui::Margin::same(14)))
            .show(ui, |ui| self.queue_panel(ui));
        self.confirm_discard(&ctx);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
        eframe::set_value(storage, THEME_KEY, &theme::active());
        eframe::set_value(storage, WORDS_KEY, &self.speller.custom);
    }

    /// Stops the engine and waits for the worker so the GPU, VRAM and temp files are released
    /// before the process exits. (The engine is also tied to our lifetime via PR_SET_PDEATHSIG.)
    fn on_exit(&mut self) {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let mut workers = Vec::new();
        if let Some(job) = &mut self.job {
            job.cancel.store(true, Ordering::Relaxed);
            workers.extend(job.worker.take());
        }
        if let Some(ai) = self.live.ai_job.take() {
            ai.cancel.store(true, Ordering::Relaxed);
            workers.push(ai.worker);
        }
        if let Some(job) = self.generate_job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            workers.push(job.worker);
        }
        if let Some(job) = self.redraw_job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            workers.push(job.worker);
        }
        if let Some((_, cancel)) = &self.flux_download {
            cancel.store(true, Ordering::Relaxed);
        }
        self.redraws.clear();
        // Stop the live renderer and drop in-memory edits and previews.
        self.live = Live::default();
        self.edits = Edits::default();
        for worker in workers {
            while !worker.is_finished() && Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            if worker.is_finished() {
                let _ = worker.join();
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------

enum RowAction {
    OpenOutput,
    ShowFolder,
    OpenInput,
    Remove,
    CopyEdits,
    PasteEdits,
    DropEdits,
}

fn row_contents(ui: &egui::Ui, rect: Rect, item: &Item) {
    let p = ui.painter();
    let thumb_rect = Rect::from_min_size(rect.min + vec2(6.0, 6.0), Vec2::splat(rect.height() - 12.0));
    p.rect_filled(thumb_rect, theme::round(6), theme::bg());
    if let Some(t) = &item.thumb {
        let [w, h] = t.size();
        let s = thumb_rect.size() / (w.max(h) as f32);
        let r = Rect::from_center_size(thumb_rect.center(), vec2(w as f32, h as f32) * s);
        p.image(t.id(), r, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), Color32::WHITE);
    }

    let x = thumb_rect.right() + 12.0;
    let right_w = 170.0;
    let name_clip = Rect::from_min_max(pos2(x, rect.top()), pos2(rect.right() - right_w - 8.0, rect.bottom()));
    p.with_clip_rect(name_clip).text(
        pos2(x, rect.top() + 11.0),
        egui::Align2::LEFT_TOP,
        &item.name,
        egui::FontId::proportional(14.0),
        theme::text(),
    );
    let mut meta = Vec::new();
    if item.is_gif {
        meta.push("GIF".to_string());
    }
    if item.has_steps() {
        meta.push("✔ applied".to_string());
    }
    if item.edits.is_some() {
        meta.push("✎ own edits".to_string());
    }
    if let Some((w, h)) = item.dims {
        meta.push(format!("{w}×{h}"));
    }
    meta.push(if item.generated.is_some() { "generated".to_string() } else { fmt_bytes(item.bytes) });
    p.with_clip_rect(name_clip).text(
        pos2(x, rect.top() + 30.0),
        egui::Align2::LEFT_TOP,
        meta.join("  ·  "),
        egui::FontId::proportional(12.0),
        theme::muted(),
    );

    let status_rect = Rect::from_min_max(pos2(rect.right() - right_w, rect.top()), pos2(rect.right() - 12.0, rect.bottom()));
    let (text, color) = match &item.status {
        Status::Pending => ("Ready".to_string(), theme::muted()),
        Status::Queued => ("Queued".to_string(), theme::muted()),
        Status::Running(f) => {
            let bar = Rect::from_min_max(pos2(status_rect.left(), status_rect.center().y + 6.0), pos2(status_rect.right(), status_rect.center().y + 11.0));
            p.rect_filled(bar, theme::round(3), theme::border());
            p.rect_filled(Rect::from_min_max(bar.min, pos2(bar.left() + bar.width() * f.max(0.02), bar.bottom())), theme::round(3), theme::accent());
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            (format!("Upscaling {:.0}%", f * 100.0), theme::accent())
        }
        Status::Done { size, secs, .. } => (format!("✔ {}×{} · {}", size.0, size.1, fmt_secs(*secs)), theme::good()),
        Status::Skipped(_) => ("Already done".to_string(), theme::muted()),
        Status::Failed(_) => ("✖ Failed".to_string(), theme::bad()),
    };
    let y = if matches!(item.status, Status::Running(_)) { status_rect.center().y - 6.0 } else { status_rect.center().y };
    p.text(pos2(status_rect.right(), y), egui::Align2::RIGHT_CENTER, text, egui::FontId::proportional(12.5), color);
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(10.0);
    ui.label(RichText::new(title).size(12.0).strong().color(theme::muted()));
}

fn hint(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(12.5).line_height(theme::line_height(12.5)).color(theme::muted()));
}

/// A button in a segmented control.
fn segment(ui: &mut egui::Ui, text: &str, selected: bool, w: f32, h: f32) -> egui::Response {
    let btn = egui::Button::new(RichText::new(text).strong())
        .min_size(vec2(w, h))
        .fill(if selected { theme::card_hover() } else { theme::panel() })
        .stroke(Stroke::new(1.0, if selected { theme::accent() } else { theme::border() }));
    ui.add(btn)
}

/// A collapsible card for one tool. Returns true when its Reset button was clicked.
fn tool_section(ui: &mut egui::Ui, title: &str, modified: bool, body: impl FnOnce(&mut egui::Ui)) -> bool {
    let mut reset = false;
    ui.add_space(6.0);
    theme::card().inner_margin(egui::Margin::symmetric(10, 6)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let id = ui.make_persistent_id(("tool", title));
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, true)
            .show_header(ui, |ui| {
                ui.label(RichText::new(title).strong());
                if modified {
                    ui.label(RichText::new("●").color(theme::accent()).size(10.0));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add_enabled(modified, egui::Button::new(RichText::new("Reset").size(12.0)).small()).clicked() {
                        reset = true;
                    }
                });
            })
            .body(|ui| {
                ui.add_space(2.0);
                body(ui);
            });
    });
    reset
}

/// A labelled slider; double-clicking the label restores `default`.
fn slider(ui: &mut egui::Ui, label: &str, v: &mut f32, range: std::ops::RangeInclusive<f32>, default: f32, decimals: usize, suffix: &str) {
    ui.horizontal(|ui| {
        let mut text = RichText::new(label).size(13.5).color(theme::text());
        if *v != default {
            text = text.color(theme::accent_text()).strong();
        }
        let label_w = (ui.available_width() * 0.32).clamp(90.0, 170.0);
        let resp = ui
            .add_sized([label_w, 22.0], egui::Label::new(text).sense(Sense::click()).truncate())
            .on_hover_text("Double-click to reset");
        if resp.double_clicked() {
            *v = default;
        }
        ui.spacing_mut().slider_width = (ui.available_width() - 74.0).max(40.0);
        ui.add(egui::Slider::new(v, range).fixed_decimals(decimals).suffix(suffix));
    });
}

/// A text box that highlights misspelled words. Corrections are listed below it and in a
/// right-click menu on each word.
fn prompt_box(ui: &mut egui::Ui, speller: &mut Speller, text: &mut String, rows: usize, example: &str) {
    let output = egui::TextEdit::multiline(text).desired_rows(rows).desired_width(f32::INFINITY).hint_text(example).show(ui);
    let response = &output.response.response;
    let cursor = output.cursor_range.filter(|_| response.has_focus()).map(|c| c.primary.index.0);
    let mistakes = speller.check(text, cursor);

    let painter = ui.painter().with_clip_rect(output.text_clip_rect);
    let at = |i: usize, prefer_next_row: bool| {
        let cursor = egui::text::CCursor { index: i.into(), prefer_next_row };
        output.galley.pos_from_cursor(cursor).translate(output.galley_pos.to_vec2())
    };
    for m in &mistakes {
        let (start, end) = (at(m.chars.start, true), at(m.chars.end, false));
        // A word too long for one line is only marked on its first.
        let right = if end.top() > start.top() { output.text_clip_rect.right() } else { end.left() };
        let rect = Rect::from_min_max(start.min, pos2(right, start.bottom()));
        painter.rect_filled(rect.expand2(vec2(1.0, 0.0)), 2.0, theme::bad().gamma_multiply(0.28));
        painter.hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.5, theme::bad()));
    }

    if response.secondary_clicked() {
        let index = response.interact_pointer_pos().map(|p| output.galley.cursor_from_pos(p - output.galley_pos).index.0);
        speller.menu = index.and_then(|i| mistakes.iter().find(|m| (m.chars.start..=m.chars.end).contains(&i)).cloned());
    }
    // The text may have changed since the menu was opened.
    let mut changed = false;
    if let Some(m) = speller.menu.clone().filter(|m| mistakes.contains(m)) {
        response.context_menu(|ui| {
            for s in &m.suggestions {
                if ui.button(RichText::new(s).strong()).clicked() {
                    text.replace_range(m.range.clone(), s);
                    changed = true;
                }
            }
            if m.suggestions.is_empty() {
                hint(ui, "No suggestions");
            }
            ui.separator();
            if ui.button(format!("Add \"{}\" to dictionary", m.word)).clicked() {
                speller.add_word(&m.word);
                changed = true;
            }
        });
        if !response.context_menu_opened() {
            speller.menu = None;
        }
    }
    if changed {
        return;
    }

    let fixable: Vec<_> = mistakes.iter().filter_map(|m| Some((m, m.sure_fix()?))).collect();
    if !fixable.is_empty() {
        let mut fix = None;
        let mut all = false;
        ui.scope(|ui| {
            ui.spacing_mut().item_spacing.y = 4.0;
            ui.spacing_mut().interact_size.y = 22.0;
            ui.horizontal_wrapped(|ui| {
                for (m, best) in fixable.iter().take(4) {
                    let label = format!("{} → {best}", m.word);
                    let button = ui.add(egui::Button::new(RichText::new(label).size(12.5)).min_size(vec2(0.0, 22.0)).small()).on_hover_text("Correct this word. Right-click it in the text for more options.");
                    if button.clicked() {
                        fix = Some((m.range.clone(), best.to_string()));
                    }
                }
                if fixable.len() > 1 {
                    all = ui.add(egui::Button::new(RichText::new("Fix all").size(12.5).strong()).min_size(vec2(0.0, 22.0)).small()).on_hover_text("Possible names are left alone.").clicked();
                }
            });
        });
        if all {
            spell::fix_all(text, &mistakes);
        } else if let Some((range, word)) = fix {
            text.replace_range(range, &word);
        }
    } else if speller.unavailable() {
        hint(ui, "Install a Hunspell dictionary, such as hunspell-en_us, to check spelling.");
    }
}

/// A grid of labelled thumbnails. Returns the index of the one that was clicked.
fn look_grid(ui: &mut egui::Ui, names: &[(&str, &str)], thumbs: &[TextureHandle], active: Option<usize>) -> Option<usize> {
    const GAP: f32 = 6.0;
    let width = ui.available_width();
    let cols = (((width + GAP) / (74.0 + GAP)) as usize).clamp(2, 6);
    let w = ((width - GAP * (cols - 1) as f32) / cols as f32).floor();
    let size = vec2(w, (w * 2.0 / 3.0).round() + 20.0);
    let mut clicked = None;
    ui.spacing_mut().item_spacing = vec2(GAP, GAP);
    for (row, chunk) in names.chunks(cols).enumerate() {
        ui.horizontal(|ui| {
            for (col, (name, description)) in chunk.iter().enumerate() {
                let i = row * cols + col;
                let selected = active == Some(i);
                let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click());
                if !description.is_empty() {
                    resp = resp.on_hover_text(*description);
                }
                let enabled = ui.is_enabled();
                resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, enabled, selected, *name));
                if resp.clicked() {
                    clicked = Some(i);
                }
                let painter = ui.painter();
                let fill = if selected || resp.hovered() { theme::card_hover() } else { theme::panel() };
                let stroke = if selected { Stroke::new(2.0, theme::accent()) } else { Stroke::new(1.0, theme::border()) };
                painter.rect(rect, theme::round(5), fill, stroke, egui::StrokeKind::Inside);
                let image = Rect::from_min_max(rect.min + vec2(3.0, 3.0), pos2(rect.right() - 3.0, rect.bottom() - 20.0));
                if let Some(t) = thumbs.get(i) {
                    painter.image(t.id(), image, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                }
                let color = if selected { theme::accent_text() } else { theme::text() };
                let at = pos2(rect.center().x, rect.bottom() - 10.0);
                painter.with_clip_rect(rect).text(at, egui::Align2::CENTER_CENTER, name, egui::FontId::proportional(11.5), color);
            }
        });
    }
    clicked
}

fn channel_color(c: Channel) -> Color32 {
    match c {
        Channel::Rgb => theme::text(),
        Channel::R => Color32::from_rgb(0xf8, 0x71, 0x71),
        Channel::G => Color32::from_rgb(0x4a, 0xde, 0x80),
        Channel::B => Color32::from_rgb(0x60, 0xa5, 0xfa),
    }
}

/// Interactive tone-curve editor.
fn curve_editor(ui: &mut egui::Ui, points: &mut Vec<[f32; 2]>, hist: Option<&[u32; 256]>, color: Color32, drag: &mut Option<usize>) {
    let side = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click_and_drag());
    let p = ui.painter_at(rect.expand(6.0));
    p.rect(rect, theme::round(6), theme::bg(), Stroke::new(1.0, theme::border()), StrokeKind::Inside);
    let to_screen = |q: [f32; 2]| pos2(rect.left() + q[0] * rect.width(), rect.bottom() - q[1] * rect.height());
    let from_screen = |s: Pos2| [((s.x - rect.left()) / rect.width()).clamp(0.0, 1.0), ((rect.bottom() - s.y) / rect.height()).clamp(0.0, 1.0)];

    if let Some(h) = hist {
        let max = h.iter().map(|&v| (v as f32).sqrt()).fold(1.0, f32::max);
        let bw = rect.width() / 256.0;
        for (i, &v) in h.iter().enumerate() {
            let hh = (v as f32).sqrt() / max * rect.height() * 0.9;
            if hh > 0.5 {
                let x = rect.left() + i as f32 * bw;
                p.rect_filled(Rect::from_min_max(pos2(x, rect.bottom() - hh), pos2(x + bw + 0.5, rect.bottom())), 0.0, color.gamma_multiply(0.12));
            }
        }
    }
    for i in 1..4 {
        let f = i as f32 / 4.0;
        let grid = Stroke::new(1.0, theme::border().gamma_multiply(0.7));
        p.line_segment([pos2(rect.left() + f * rect.width(), rect.top()), pos2(rect.left() + f * rect.width(), rect.bottom())], grid);
        p.line_segment([pos2(rect.left(), rect.top() + f * rect.height()), pos2(rect.right(), rect.top() + f * rect.height())], grid);
    }
    p.line_segment([rect.left_bottom(), rect.right_top()], Stroke::new(1.0, theme::muted().gamma_multiply(0.35)));

    // Interaction.
    let hit = |pos: Pos2, pts: &[[f32; 2]]| {
        pts.iter().enumerate().map(|(i, q)| (i, to_screen(*q).distance(pos))).filter(|(_, d)| *d < 10.0).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
    };
    if let Some(pos) = resp.interact_pointer_pos() {
        if resp.drag_started() || (resp.clicked() && drag.is_none()) {
            *drag = hit(pos, points).or_else(|| {
                let q = from_screen(pos);
                let i = points.partition_point(|p| p[0] < q[0]);
                let free = (i == 0 || q[0] - points[i - 1][0] > 0.02) && (i == points.len() || points[i][0] - q[0] > 0.02);
                free.then(|| {
                    points.insert(i, q);
                    i
                })
            });
        }
        if let Some(i) = *drag
            && i < points.len()
            && (resp.dragged() || resp.drag_started())
        {
            let q = from_screen(pos);
            let lo = if i == 0 { 0.0 } else { points[i - 1][0] + 0.01 };
            let hi = if i + 1 == points.len() { 1.0 } else { points[i + 1][0] - 0.01 };
            points[i] = [q[0].clamp(lo, hi.max(lo)), q[1]];
        }
    }
    if resp.drag_stopped() || resp.clicked() {
        *drag = None;
    }
    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos()
        && let Some(i) = hit(pos, points)
        && points.len() > 2
    {
        points.remove(i);
    }

    let table = adjust::curve_table(points, 129);
    let line: Vec<Pos2> = table.iter().enumerate().map(|(i, &y)| to_screen([i as f32 / 128.0, y])).collect();
    p.add(egui::Shape::line(line, Stroke::new(2.0, color)));
    let hovered = resp.hover_pos().and_then(|pos| hit(pos, points));
    for (i, q) in points.iter().enumerate() {
        let active = *drag == Some(i) || hovered == Some(i);
        p.circle(to_screen(*q), if active { 6.0 } else { 4.5 }, if active { theme::accent() } else { theme::bg() }, Stroke::new(1.5, color));
    }
    if let Some(i) = drag.or(hovered)
        && let Some(q) = points.get(i)
    {
        p.text(rect.left_top() + vec2(8.0, 6.0), egui::Align2::LEFT_TOP, format!("{:.0} → {:.0}", q[0] * 255.0, q[1] * 255.0), egui::FontId::proportional(12.0), theme::muted());
    }
}

fn accent_button(text: &str, size: Vec2) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text).strong().color(theme::on_accent()))
        .min_size(size)
        .fill(theme::accent())
        .stroke(Stroke::NONE)
        .corner_radius(theme::round(9))
}

fn chip(painter: &egui::Painter, anchor: Pos2, text: &str, right: bool) {
    let galley = painter.layout_no_wrap(text.to_string(), egui::FontId::proportional(12.0), Color32::WHITE);
    let size = galley.size() + vec2(16.0, 8.0);
    let min = if right { anchor - vec2(size.x, 0.0) } else { anchor };
    let r = Rect::from_min_size(min, size);
    painter.rect_filled(r, theme::round(255), Color32::from_black_alpha(170));
    painter.galley(r.min + vec2(8.0, 4.0), galley, Color32::WHITE);
}

/// Before/after compare view with a draggable split, scroll zoom and drag pan. Returns a painter
/// clipped to the image area for overlays, or `None` while nothing is shown yet.
#[allow(clippy::too_many_arguments)]
fn draw_compare(
    ui: &mut egui::Ui,
    area: Rect,
    resp: &egui::Response,
    view: &mut View,
    before: Option<Result<&Anim, &str>>,
    after: Option<&Anim>,
    labels: (&str, &str),
    loading_after: bool,
) -> Option<egui::Painter> {
    let ctx = ui.ctx().clone();
    let before = match before {
        None => {
            spinner_at(ui, area);
            return None;
        }
        Some(Err(e)) => {
            error_at(ui, area, e);
            return None;
        }
        Some(Ok(a)) => a,
    };

    // Fit the image into the area, keeping aspect.
    let aspect = after.map_or(before.aspect(), Anim::aspect);
    let inner = area.shrink(8.0);
    let mut size = vec2(inner.width(), inner.width() / aspect);
    if size.y > inner.height() {
        size = vec2(inner.height() * aspect, inner.height());
    }
    let img = Rect::from_center_size(inner.center(), size);

    // Zoom (scroll wheel) around the cursor and pan (drag).
    let v = 1.0 / view.zoom;
    if resp.hovered()
        && let Some(p) = resp.hover_pos()
    {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let rel = (p - img.min) / img.size();
            let uv = view.center - Vec2::splat(v / 2.0) + rel * v;
            view.zoom = (view.zoom * (scroll * 0.004).exp()).clamp(1.0, 32.0);
            let v = 1.0 / view.zoom;
            view.center = uv - rel * v + Vec2::splat(v / 2.0);
        }
    }
    let split_x = img.left() + view.split * img.width();
    if resp.drag_started() {
        view.dragging_split = after.is_some() && resp.interact_pointer_pos().is_some_and(|p| (p.x - split_x).abs() < 14.0);
    }
    if resp.dragged() {
        if view.dragging_split {
            if let Some(p) = resp.interact_pointer_pos() {
                view.split = ((p.x - img.left()) / img.width()).clamp(0.0, 1.0);
            }
        } else {
            view.center -= resp.drag_delta() / img.size() / view.zoom;
        }
    }
    if resp.double_clicked() {
        view.zoom = 1.0;
    }
    let v = 1.0 / view.zoom;
    view.center = vec2(view.center.x.clamp(v / 2.0, 1.0 - v / 2.0), view.center.y.clamp(v / 2.0, 1.0 - v / 2.0));
    let uv = Rect::from_center_size(pos2(view.center.x, view.center.y), Vec2::splat(v));

    let painter = ui.painter().with_clip_rect(area);
    match after {
        None => {
            painter.image(before.current(&ctx).id(), img, uv, Color32::WHITE);
            chip(&painter, img.left_top() + vec2(8.0, 8.0), labels.0, false);
            if loading_after {
                spinner_at(ui, Rect::from_center_size(img.center(), vec2(40.0, 40.0)));
            }
        }
        Some(after) => {
            let split_x = img.left() + view.split * img.width();
            let left = Rect::from_min_max(img.min, pos2(split_x, img.max.y));
            let right = Rect::from_min_max(pos2(split_x, img.min.y), img.max);
            painter.with_clip_rect(left.intersect(area)).image(before.current(&ctx).id(), img, uv, Color32::WHITE);
            painter.with_clip_rect(right.intersect(area)).image(after.current(&ctx).id(), img, uv, Color32::WHITE);
            painter.line_segment([pos2(split_x, img.top()), pos2(split_x, img.bottom())], Stroke::new(2.0, Color32::WHITE));
            let knob = pos2(split_x, img.center().y);
            painter.circle(knob, 13.0, theme::accent(), Stroke::new(2.0, Color32::WHITE));
            painter.text(knob, egui::Align2::CENTER_CENTER, "⇔", egui::FontId::proportional(14.0), theme::on_accent());
            chip(&painter, img.left_top() + vec2(8.0, 8.0), labels.0, false);
            chip(&painter, pos2(img.right() - 8.0, img.top() + 8.0), labels.1, true);
            if resp.hovered() && resp.hover_pos().is_some_and(|p| (p.x - split_x).abs() < 14.0) {
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
    }
    Some(painter)
}

fn spinner_at(ui: &mut egui::Ui, rect: Rect) {
    ui.put(Rect::from_center_size(rect.center(), vec2(32.0, 32.0)), egui::Spinner::new().size(32.0));
}

fn error_at(ui: &egui::Ui, rect: Rect, e: &str) {
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, e, egui::FontId::proportional(13.0), theme::bad());
}

fn spawn_gpu_probe(engine: &Engine, tx: &Tx) {
    let (engine, tx) = (engine.clone(), tx.clone());
    std::thread::spawn(move || tx.send(Msg::Gpus(engine.list_gpus())));
}

/// Background thread that renders live edit previews, always skipping to the newest request.
/// It ends when the app (holding the sender) is dropped.
fn spawn_renderer(tx: &Tx) -> Sender<RenderRequest> {
    let (req_tx, req_rx) = channel::<RenderRequest>();
    let tx = tx.clone();
    std::thread::spawn(move || {
        while let Ok(mut req) = req_rx.recv() {
            while let Ok(newer) = req_rx.try_recv() {
                req = newer;
            }
            let (before, after) = render_live(&req);
            let to_color = |img: RgbaImage| ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
            tx.send(Msg::Rendered { id: req.id, generation: req.generation, before: to_color(before), after: to_color(after) });
        }
    });
    req_tx
}

/// Returns (original with only the rotation/flip applied, fully edited image).
fn render_live(req: &RenderRequest) -> (RgbaImage, RgbaImage) {
    let pre = &req.edits.pre;
    let before = pre.transform_only().apply((*req.source).clone(), 1.0);
    // Pixels of the final export, to scale radii so the preview matches it.
    let (fw, fh) = pre.output_size(req.full.0, req.full.1);
    let export_long = (fw.max(fh) * req.scale).max(1) as f32;
    let after = match &req.ai {
        Some(ai) => req.edits.post.apply((**ai).clone(), ai.width().max(ai.height()) as f32 / export_long),
        None => {
            let src_scale = req.source.width() as f32 / req.full.0.max(1) as f32;
            let img = match &req.redrawn {
                Some(r) => (**r).clone(),
                None => pre.apply((*req.source).clone(), src_scale),
            };
            let s = img.width().max(img.height()) as f32 / export_long;
            req.edits.post.apply(img, s)
        }
    };
    (before, after)
}

/// Decodes the selected image (first frame for GIFs) at live-edit size.
fn spawn_live_source(id: usize, revision: u64, path: PathBuf, applied: Option<Arc<RgbaImage>>, is_gif: bool, tx: &Tx) {
    let tx = tx.clone();
    std::thread::spawn(move || {
        let src = (|| -> anyhow::Result<LiveSource> {
            let img = if let Some(img) = applied {
                (*img).clone()
            } else if is_gif {
                let mut frames = GifDecoder::new(std::io::BufReader::new(std::fs::File::open(&path)?))?.into_frames();
                frames.next().ok_or_else(|| anyhow::anyhow!("GIF has no frames"))??.into_buffer()
            } else {
                pipeline::open_image(&path)?.into_rgba8()
            };
            let full = img.dimensions();
            let image = fit_within(img, LIVE_SIZE);
            let histograms = Box::new(adjust::histograms(&image));
            Ok(LiveSource { id, image: Arc::new(image), full, is_gif, histograms })
        })()
        .map_err(|e| format!("{e:#}"));
        tx.send(Msg::LiveSource { id, revision, src });
    });
}

/// Downscales so the longest side is at most `max`.
fn fit_within(img: RgbaImage, max: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    if w.max(h) <= max {
        return img;
    }
    let s = max as f32 / w.max(h) as f32;
    let (nw, nh) = (((w as f32 * s).round() as u32).max(1), ((h as f32 * s).round() as u32).max(1));
    image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Lanczos3)
}

/// Loads an image (or every GIF frame) downscaled to a texture-friendly size.
fn spawn_preview_load(id: usize, path: PathBuf, after: bool, tx: &Tx) {
    let tx = tx.clone();
    std::thread::spawn(move || {
        let frames = load_preview_frames(&path).map_err(|e| format!("{e:#}"));
        tx.send(Msg::Preview { id, after, frames });
    });
}

fn load_preview_frames(path: &Path) -> anyhow::Result<Vec<(ColorImage, f64)>> {
    let to_color = |img: image::RgbaImage| ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
    if pipeline::is_gif(path) {
        let frames = GifDecoder::new(std::io::BufReader::new(std::fs::File::open(path)?))?.into_frames().collect_frames()?;
        let n = frames.len().max(1) as f64;
        // Keep the whole animation under ~256 MB of textures.
        let budget = (64_000_000.0 / n).min(900.0 * 900.0);
        Ok(frames
            .into_iter()
            .map(|f| {
                let (num, den) = f.delay().numer_denom_ms();
                let img = f.into_buffer();
                let px = (img.width() * img.height()) as f64;
                let img = if px > budget {
                    let s = (budget / px).sqrt();
                    let (w, h) = (((img.width() as f64 * s) as u32).max(1), ((img.height() as f64 * s) as u32).max(1));
                    image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle)
                } else {
                    img
                };
                (to_color(img), num as f64 / den.max(1) as f64 / 1000.0)
            })
            .collect())
    } else {
        let img = pipeline::open_image(path)?;
        let img = if img.width().max(img.height()) > 4096 { img.thumbnail(4096, 4096) } else { img };
        Ok(vec![(to_color(img.into_rgba8()), 0.0)])
    }
}

fn is_supported(path: &Path) -> bool {
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if !IMAGE_EXTS.contains(&ext.as_str()) {
        return false;
    }
    // Skip our own outputs (name_x2.png etc.) and partial writes when scanning folders.
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let ours = stem.len() > 3 && stem.as_bytes()[stem.len() - 3..].starts_with(b"_x") && matches!(stem.as_bytes()[stem.len() - 1], b'2'..=b'4');
    !ours && !path.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.'))
}

fn scan_dir(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        let mut entries: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                stack.push(p);
            } else if is_supported(&p) {
                out.push(p);
            }
        }
    }
    out
}

fn open_path(path: &Path) {
    let _ = std::process::Command::new("xdg-open").arg(path).spawn();
}

fn fmt_bytes(b: u64) -> String {
    match b {
        b if b >= 1 << 20 => format!("{:.1} MB", b as f64 / (1 << 20) as f64),
        b if b >= 1 << 10 => format!("{:.0} KB", b as f64 / 1024.0),
        b => format!("{b} B"),
    }
}

fn fmt_secs(s: f32) -> String {
    let s = s.max(0.0);
    if s < 60.0 {
        format!("{s:.1}s")
    } else if s < 3600.0 {
        format!("{}m {:02}s", (s / 60.0) as u32, (s % 60.0) as u32)
    } else {
        format!("{}h {:02}m", (s / 3600.0) as u32, ((s % 3600.0) / 60.0) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsaved_follows_the_working_image() {
        let image = || Arc::new(RgbaImage::new(2, 2));
        let mut item = Item::new(0, "a.png".into());
        assert!(!item.unsaved(), "a plain file is already on disk");
        let first = image();
        item.source = Some(first.clone());
        assert!(item.unsaved());
        item.mark_saved();
        assert!(!item.unsaved());
        item.source = Some(image());
        assert!(item.unsaved(), "changed since it was saved");
        item.source = Some(first);
        assert!(!item.unsaved(), "undone back to the saved image");
    }
}
