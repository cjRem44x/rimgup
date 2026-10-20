//! The desktop GUI.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, Layout, Pos2, Rect, RichText, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Vec2, pos2, vec2,
};
use image::AnimationDecoder;
use image::codecs::gif::GifDecoder;

use crate::engine::{Engine, Model};
use crate::pipeline::{self, AnimFormat, Event, IMAGE_EXTS, OutFormat, Settings, Smoothing};
use crate::theme;

const SETTINGS_KEY: &str = "settings";
const THUMB: u32 = 96;

pub fn run(initial: Vec<PathBuf>) -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("rimgup")
            .with_app_id("rimgup")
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
}

struct Job {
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

#[derive(Default)]
struct Preview {
    id: Option<usize>,
    before: Option<Result<Anim, String>>,
    after: Option<Result<Anim, String>>,
    after_requested: bool,
    split: f32,
    zoom: f32,
    center: Vec2,
    dragging_split: bool,
}

impl Preview {
    fn reset(&mut self, id: Option<usize>) {
        *self = Preview { id, split: 0.5, zoom: 1.0, center: vec2(0.5, 0.5), ..Default::default() };
    }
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
    notice: Option<(String, Color32)>,
    scanning: usize,
    tx: Tx,
    rx: Receiver<Msg>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> App {
        theme::apply(&cc.egui_ctx);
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
        crate::on_terminate(move || {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            ctx.request_repaint();
        });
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
                    self.notice = Some(("Engine installed — ready to upscale.".into(), theme::GOOD));
                }
                Msg::Installed(Err(e)) => self.engine = EngineState::Error(e),
                Msg::Gpus(g) => self.gpus = g,
                Msg::ModelProgress(m, p) => {
                    self.model_downloads.insert(m, p);
                }
                Msg::ModelInstalled(m, res) => {
                    self.model_downloads.remove(&m);
                    match res {
                        Ok(()) => self.notice = Some((format!("{} downloaded.", m.label()), theme::GOOD)),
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
        match ev {
            Event::Progress(id, f) => self.set_status(id, Status::Running(f)),
            Event::Done { id, output, size, secs } => self.set_status(id, Status::Done { output, size, secs }),
            Event::Skipped { id, output } => self.set_status(id, Status::Skipped(output)),
            Event::Failed(id, e) => self.set_status(id, Status::Failed(e)),
            Event::Finished { cancelled } => {
                if let Some(job) = self.job.take() {
                    let failed = self.count(&job.ids, |s| matches!(s, Status::Failed(_)));
                    let done = self.count(&job.ids, |s| matches!(s, Status::Done { .. }));
                    let secs = job.started.elapsed().as_secs_f32();
                    self.notice = Some(if cancelled {
                        ("Cancelled.".into(), theme::WARN)
                    } else if failed > 0 {
                        (format!("Finished with {failed} failed ({done} upscaled in {}).", fmt_secs(secs)), theme::WARN)
                    } else {
                        (format!("All done — {done} upscaled in {}.", fmt_secs(secs)), theme::GOOD)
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
            self.items.push(Item {
                id,
                name: path.file_name().unwrap_or_default().to_string_lossy().into_owned(),
                is_gif: pipeline::is_gif(&path),
                bytes: std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
                path,
                dims: None,
                status: Status::Pending,
                thumb: None,
                thumb_requested: false,
            });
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

    fn remove(&mut self, keep: impl Fn(&Item) -> bool) {
        let running: HashSet<usize> = self.job.as_ref().map(|j| j.ids.iter().copied().collect()).unwrap_or_default();
        self.items.retain(|i| running.contains(&i.id) || keep(i));
        self.known = self.items.iter().map(|i| i.path.clone()).collect();
        if self.selected.is_some_and(|id| self.item(id).is_none()) {
            self.selected = None;
        }
    }

    fn start(&mut self) {
        let EngineState::Ready(engine) = &self.engine else { return };
        let mut ids = Vec::new();
        let mut work = Vec::new();
        for item in &mut self.items {
            if matches!(item.status, Status::Pending | Status::Failed(_)) {
                item.status = Status::Queued;
                ids.push(item.id);
                work.push((item.id, item.path.clone()));
            }
        }
        if work.is_empty() {
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.notice = None;
        let (engine, settings, tx) = (engine.clone(), self.settings.clone(), self.tx.clone());
        let flag = cancel.clone();
        let worker = std::thread::spawn(move || {
            pipeline::run(&engine, work, &settings, &flag, &|ev| tx.send(Msg::Pipeline(ev)));
        });
        self.job = Some(Job { cancel, worker: Some(worker), ids, started: Instant::now() });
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
        let (id, path, tx) = (item.id, item.path.clone(), self.tx.clone());
        rayon::spawn(move || match pipeline::open_image(&path) {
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
                spawn_preview_load(item.id, item.path.clone(), false, &self.tx);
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

    // --- UI -----------------------------------------------------------------------------------

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("◆").color(theme::ACCENT).size(22.0));
            ui.label(RichText::new("rimgup").size(20.0).strong());
            ui.label(RichText::new("AI image & GIF upscaler").color(theme::MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (dot, text) = match &self.engine {
                    EngineState::Ready(_) => {
                        let gpu = match self.settings.gpu {
                            Some(id) => self.gpus.iter().find(|g| g.0 == id).map(|g| g.1.clone()),
                            None => self.gpus.first().map(|g| g.1.clone()),
                        };
                        (theme::GOOD, gpu.unwrap_or_else(|| "Vulkan engine ready".into()))
                    }
                    EngineState::Installing(_) => (theme::WARN, "Installing engine…".into()),
                    EngineState::Missing => (theme::WARN, "Engine not installed".into()),
                    EngineState::Error(_) => (theme::BAD, "Engine error".into()),
                };
                egui::Frame::new()
                    .fill(theme::CARD)
                    .stroke(Stroke::new(1.0, theme::BORDER))
                    .corner_radius(CornerRadius::same(255))
                    .inner_margin(egui::Margin::symmetric(12, 5))
                    .show(ui, |ui| {
                        // Inherits the right-to-left layout, so the dot is added last to sit on the left.
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(text).size(13.0));
                            ui.label(RichText::new("●").color(dot).size(11.0));
                        });
                    });
            });
        });
    }

    fn settings_panel(&mut self, ui: &mut egui::Ui) {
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
                            .fill(if sel { theme::CARD_HOVER } else { theme::PANEL })
                            .stroke(Stroke::new(1.0, if sel { theme::ACCENT } else { theme::BORDER }));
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
                        .fill(if selected { theme::ACCENT_DIM } else { theme::CARD })
                        .stroke(Stroke::new(1.0, if selected { theme::ACCENT } else { theme::BORDER }))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(egui::Margin::symmetric(11, 7));
                    let resp = frame
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(model.label()).strong());
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if let Some(p) = downloading {
                                        ui.label(RichText::new(format!("{:.0}%", p * 100.0)).size(11.5).color(theme::ACCENT));
                                        ui.add(egui::Spinner::new().size(12.0));
                                    } else if !installed && let Some(extra) = model.extra() {
                                        ui.label(RichText::new(format!("⬇ {} MB", extra.size_mb)).size(11.5).color(theme::MUTED));
                                    }
                                });
                            });
                            ui.label(RichText::new(model.description()).color(theme::MUTED).size(12.0));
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
                    ui.label(RichText::new(e).color(theme::BAD).size(12.0));
                }
                hint(ui, "Extra models are from the Upscayl project; Remacri and UltraSharp are licensed for non-commercial use.");

                section(ui, "SCALE");
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 16.0) / 3.0;
                    for s in [2, 3, 4] {
                        let sel = self.settings.scale == s;
                        let btn = egui::Button::new(RichText::new(format!("{s}×")).strong().size(15.0))
                            .min_size(vec2(w, 36.0))
                            .fill(if sel { theme::ACCENT } else { theme::CARD })
                            .stroke(Stroke::new(1.0, if sel { theme::ACCENT } else { theme::BORDER }));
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
                hint(ui, &format!("Files are named  name_x{}.ext", self.settings.scale));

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
        theme::card().stroke(Stroke::new(1.0, theme::ACCENT_DIM)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Set up the upscaling engine").strong().size(15.0));
            ui.label(
                RichText::new(
                    "rimgup uses Real-ESRGAN (ncnn-vulkan), which runs on your GPU through Vulkan. \
                     It is a one-time ~47 MB download into ~/.local/share/rimgup.",
                )
                .color(theme::MUTED),
            );
            match state {
                Some(Ok(p)) => {
                    ui.add(egui::ProgressBar::new(p).fill(theme::ACCENT).show_percentage().desired_height(8.0));
                }
                other => {
                    if let Some(Err(e)) = other {
                        ui.label(RichText::new(e).color(theme::BAD));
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
                    self.remove(|_| false);
                }
                let finished = self.items.iter().any(|i| i.status.output().is_some());
                if ui.add_enabled(finished, egui::Button::new("Remove finished")).clicked() {
                    self.remove(|i| i.status.output().is_none());
                }
                if self.scanning > 0 {
                    ui.add(egui::Spinner::new());
                    ui.label(RichText::new("Scanning…").color(theme::MUTED));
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
                    theme::ACCENT_DIM
                } else if resp.hovered() {
                    theme::CARD_HOVER
                } else {
                    theme::CARD
                };
                let p = ui.painter();
                p.rect(rect, 9.0, fill, Stroke::new(1.0, if selected { theme::ACCENT } else { theme::BORDER }), StrokeKind::Inside);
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
                resp.context_menu(|ui| {
                    if ui.add_enabled(has_out, egui::Button::new("Open result")).clicked() {
                        action = Some((id, RowAction::OpenOutput));
                    }
                    if ui.add_enabled(has_out, egui::Button::new("Show result in folder")).clicked() {
                        action = Some((id, RowAction::ShowFolder));
                    }
                    if ui.button("Open original").clicked() {
                        action = Some((id, RowAction::OpenInput));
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
                RowAction::Remove => self.remove(|i| i.id != id),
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
            14.0,
            if hovering { theme::ACCENT_DIM.gamma_multiply(0.5) } else { theme::BG },
            Stroke::new(1.5, if hovering { theme::ACCENT } else { theme::BORDER }),
            StrokeKind::Inside,
        );
        let c = rect.center();
        p.text(c - vec2(0.0, 34.0), egui::Align2::CENTER_CENTER, "⇪", egui::FontId::proportional(40.0), theme::ACCENT);
        p.text(c + vec2(0.0, 14.0), egui::Align2::CENTER_CENTER, "Drop images, GIFs or folders here", egui::FontId::proportional(18.0), theme::TEXT);
        p.text(
            c + vec2(0.0, 40.0),
            egui::Align2::CENTER_CENTER,
            "JPG · PNG · WebP · GIF · BMP · TIFF",
            egui::FontId::proportional(13.0),
            theme::MUTED,
        );
    }

    fn preview_panel(&mut self, ui: &mut egui::Ui) {
        let Some(item) = self.preview.id.and_then(|id| self.item(id)) else {
            ui.centered_and_justified(|ui| ui.label(RichText::new("Select an image to preview").color(theme::MUTED)));
            return;
        };
        let name = item.name.clone();
        let dims = item.dims;
        let status = item.status.clone();
        let input = item.path.clone();

        ui.label(RichText::new(&name).strong().size(15.0));
        let mut info = String::new();
        if let Some((w, h)) = dims {
            info = format!("{w}×{h}");
        }
        if let Status::Done { size, .. } = &status {
            info = format!("{info}  →  {}×{}", size.0, size.1);
        }
        ui.label(RichText::new(info).color(theme::MUTED));

        let bottom_h = 44.0;
        let avail = ui.available_size() - vec2(0.0, bottom_h);
        let (rect, resp) = ui.allocate_exact_size(avail.max(vec2(10.0, 10.0)), Sense::click_and_drag());
        ui.painter().rect_filled(rect, 10.0, theme::BG);
        self.draw_compare(ui, rect, &resp);

        ui.horizontal(|ui| {
            if let Some(out) = status.output() {
                let out = out.to_path_buf();
                if ui.button("Open result").clicked() {
                    open_path(&out);
                }
                if ui.button("Show in folder").clicked()
                    && let Some(dir) = out.parent()
                {
                    open_path(dir);
                }
            } else if ui.button("Open original").clicked() {
                open_path(&input);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.preview.zoom > 1.01 {
                    if ui.small_button("Reset zoom").clicked() {
                        self.preview.zoom = 1.0;
                        self.preview.center = vec2(0.5, 0.5);
                    }
                    ui.label(RichText::new(format!("{:.0}%", self.preview.zoom * 100.0)).color(theme::MUTED));
                } else {
                    ui.label(RichText::new("Scroll to zoom · drag to pan").color(theme::MUTED).size(12.0));
                }
            });
        });
    }

    fn draw_compare(&mut self, ui: &mut egui::Ui, area: Rect, resp: &egui::Response) {
        let ctx = ui.ctx().clone();
        let pv = &mut self.preview;
        let before = match &pv.before {
            None => return spinner_at(ui, area),
            Some(Err(e)) => return error_at(ui, area, e),
            Some(Ok(a)) => a,
        };
        let after = match &pv.after {
            Some(Ok(a)) => Some(a),
            _ => None,
        };
        let loading_after = pv.after_requested && pv.after.is_none();

        // Fit the image into the area, keeping aspect.
        let aspect = after.map_or(before.aspect(), Anim::aspect);
        let inner = area.shrink(8.0);
        let mut size = vec2(inner.width(), inner.width() / aspect);
        if size.y > inner.height() {
            size = vec2(inner.height() * aspect, inner.height());
        }
        let img = Rect::from_center_size(inner.center(), size);

        // Zoom (scroll wheel) around the cursor and pan (drag).
        let view = 1.0 / pv.zoom;
        if resp.hovered()
            && let Some(p) = resp.hover_pos()
        {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let rel = (p - img.min) / img.size();
                let uv = pv.center - Vec2::splat(view / 2.0) + rel * view;
                pv.zoom = (pv.zoom * (scroll * 0.004).exp()).clamp(1.0, 32.0);
                let v = 1.0 / pv.zoom;
                pv.center = uv - rel * v + Vec2::splat(v / 2.0);
            }
        }
        let split_x = img.left() + pv.split * img.width();
        if resp.drag_started() {
            pv.dragging_split = after.is_some() && resp.interact_pointer_pos().is_some_and(|p| (p.x - split_x).abs() < 14.0);
        }
        if resp.dragged() {
            if pv.dragging_split {
                if let Some(p) = resp.interact_pointer_pos() {
                    pv.split = ((p.x - img.left()) / img.width()).clamp(0.0, 1.0);
                }
            } else {
                pv.center -= resp.drag_delta() / img.size() / pv.zoom;
            }
        }
        if resp.double_clicked() {
            pv.zoom = 1.0;
        }
        let v = 1.0 / pv.zoom;
        pv.center = vec2(pv.center.x.clamp(v / 2.0, 1.0 - v / 2.0), pv.center.y.clamp(v / 2.0, 1.0 - v / 2.0));
        let uv = Rect::from_center_size(pos2(pv.center.x, pv.center.y), Vec2::splat(v));

        let painter = ui.painter().with_clip_rect(area);
        match after {
            None => {
                painter.image(before.current(&ctx).id(), img, uv, Color32::WHITE);
                chip(&painter, img.left_top() + vec2(8.0, 8.0), "Original", false);
                if loading_after {
                    spinner_at(ui, Rect::from_center_size(img.center(), vec2(40.0, 40.0)));
                }
            }
            Some(after) => {
                let split_x = img.left() + pv.split * img.width();
                let left = Rect::from_min_max(img.min, pos2(split_x, img.max.y));
                let right = Rect::from_min_max(pos2(split_x, img.min.y), img.max);
                painter.with_clip_rect(left.intersect(area)).image(before.current(&ctx).id(), img, uv, Color32::WHITE);
                painter.with_clip_rect(right.intersect(area)).image(after.current(&ctx).id(), img, uv, Color32::WHITE);
                painter.line_segment([pos2(split_x, img.top()), pos2(split_x, img.bottom())], Stroke::new(2.0, Color32::WHITE));
                let knob = pos2(split_x, img.center().y);
                painter.circle(knob, 13.0, theme::ACCENT, Stroke::new(2.0, Color32::WHITE));
                painter.text(knob, egui::Align2::CENTER_CENTER, "⇔", egui::FontId::proportional(14.0), Color32::WHITE);
                chip(&painter, img.left_top() + vec2(8.0, 8.0), "Before", false);
                chip(&painter, pos2(img.right() - 8.0, img.top() + 8.0), "After", true);
                if resp.hovered()
                    && resp.hover_pos().is_some_and(|p| (p.x - split_x).abs() < 14.0)
                {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }
            }
        }
        if let Some(Err(e)) = &pv.after {
            chip(&painter, pos2(img.right() - 8.0, img.top() + 8.0), &format!("Can't load result: {e}"), true);
        }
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
                        .fill(theme::BAD.gamma_multiply(0.35))
                        .stroke(Stroke::new(1.0, theme::BAD));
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
                        ui.add(egui::ProgressBar::new(progress).fill(theme::ACCENT).desired_height(8.0).desired_width(ui.available_width()));
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
                    } else if let Some((text, color)) = &self.notice {
                        ui.add_space(8.0);
                        ui.label(RichText::new(text).color(*color));
                    } else {
                        ui.add_space(8.0);
                        let total = self.items.len();
                        let done = self.items.iter().filter(|i| i.status.output().is_some()).count();
                        ui.label(RichText::new(format!("{total} in queue · {done} done · {pending} to go")).color(theme::MUTED));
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
            && let Some(id) = self.selected
        {
            self.remove(|i| i.id != id);
        }
        self.sync_preview();

        let pad = |x: i8, y: i8| egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(x, y));
        egui::Panel::top("header")
            .frame(pad(16, 10).stroke(Stroke::new(1.0, theme::BORDER)))
            .show(ui, |ui| self.header(ui));
        egui::Panel::bottom("status")
            .frame(pad(16, 8).stroke(Stroke::new(1.0, theme::BORDER)))
            .show(ui, |ui| self.bottom_bar(ui));
        egui::Panel::left("settings")
            .resizable(false)
            .exact_size(300.0)
            .frame(pad(14, 8))
            .show(ui, |ui| self.settings_panel(ui));
        egui::Panel::right("preview")
            .resizable(true)
            .default_size(480.0)
            .size_range(320.0..=900.0)
            .frame(pad(14, 12))
            .show(ui, |ui| self.preview_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG).inner_margin(egui::Margin::same(14)))
            .show(ui, |ui| self.queue_panel(ui));
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
    }

    /// Stops the engine and waits for the worker so the GPU, VRAM and temp files are released
    /// before the process exits. (The engine is also tied to our lifetime via PR_SET_PDEATHSIG.)
    fn on_exit(&mut self) {
        if let Some(job) = &mut self.job {
            job.cancel.store(true, Ordering::Relaxed);
            if let Some(worker) = job.worker.take() {
                let deadline = Instant::now() + std::time::Duration::from_secs(5);
                while !worker.is_finished() && Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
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
}

fn row_contents(ui: &egui::Ui, rect: Rect, item: &Item) {
    let p = ui.painter();
    let thumb_rect = Rect::from_min_size(rect.min + vec2(6.0, 6.0), Vec2::splat(rect.height() - 12.0));
    p.rect_filled(thumb_rect, 6.0, theme::BG);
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
        theme::TEXT,
    );
    let mut meta = Vec::new();
    if item.is_gif {
        meta.push("GIF".to_string());
    }
    if let Some((w, h)) = item.dims {
        meta.push(format!("{w}×{h}"));
    }
    meta.push(fmt_bytes(item.bytes));
    p.with_clip_rect(name_clip).text(
        pos2(x, rect.top() + 30.0),
        egui::Align2::LEFT_TOP,
        meta.join("  ·  "),
        egui::FontId::proportional(12.0),
        theme::MUTED,
    );

    let status_rect = Rect::from_min_max(pos2(rect.right() - right_w, rect.top()), pos2(rect.right() - 12.0, rect.bottom()));
    let (text, color) = match &item.status {
        Status::Pending => ("Ready".to_string(), theme::MUTED),
        Status::Queued => ("Queued".to_string(), theme::MUTED),
        Status::Running(f) => {
            let bar = Rect::from_min_max(pos2(status_rect.left(), status_rect.center().y + 6.0), pos2(status_rect.right(), status_rect.center().y + 11.0));
            p.rect_filled(bar, 3.0, theme::BORDER);
            p.rect_filled(Rect::from_min_max(bar.min, pos2(bar.left() + bar.width() * f.max(0.02), bar.bottom())), 3.0, theme::ACCENT);
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            (format!("Upscaling {:.0}%", f * 100.0), theme::ACCENT)
        }
        Status::Done { size, secs, .. } => (format!("✔ {}×{} · {}", size.0, size.1, fmt_secs(*secs)), theme::GOOD),
        Status::Skipped(_) => ("Already done".to_string(), theme::MUTED),
        Status::Failed(_) => ("✖ Failed".to_string(), theme::BAD),
    };
    let y = if matches!(item.status, Status::Running(_)) { status_rect.center().y - 6.0 } else { status_rect.center().y };
    p.text(pos2(status_rect.right(), y), egui::Align2::RIGHT_CENTER, text, egui::FontId::proportional(12.5), color);
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(10.0);
    ui.label(RichText::new(title).size(11.5).strong().color(theme::MUTED));
}

fn hint(ui: &mut egui::Ui, text: &str) {
    ui.label(RichText::new(text).size(12.0).color(theme::MUTED));
}

fn accent_button(text: &str, size: Vec2) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text).strong().color(Color32::WHITE))
        .min_size(size)
        .fill(theme::ACCENT)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(9))
}

fn chip(painter: &egui::Painter, anchor: Pos2, text: &str, right: bool) {
    let galley = painter.layout_no_wrap(text.to_string(), egui::FontId::proportional(12.0), Color32::WHITE);
    let size = galley.size() + vec2(16.0, 8.0);
    let min = if right { anchor - vec2(size.x, 0.0) } else { anchor };
    let r = Rect::from_min_size(min, size);
    painter.rect_filled(r, 255.0, Color32::from_black_alpha(170));
    painter.galley(r.min + vec2(8.0, 4.0), galley, Color32::WHITE);
}

fn spinner_at(ui: &mut egui::Ui, rect: Rect) {
    ui.put(Rect::from_center_size(rect.center(), vec2(32.0, 32.0)), egui::Spinner::new().size(32.0));
}

fn error_at(ui: &egui::Ui, rect: Rect, e: &str) {
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, e, egui::FontId::proportional(13.0), theme::BAD);
}

fn spawn_gpu_probe(engine: &Engine, tx: &Tx) {
    let (engine, tx) = (engine.clone(), tx.clone());
    std::thread::spawn(move || tx.send(Msg::Gpus(engine.list_gpus())));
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
