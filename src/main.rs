mod adjust;
mod animenc;
mod app;
mod engine;
mod pipeline;
mod redraw;
mod theme;

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use anyhow::{Result, bail};

use engine::{Engine, Model};
use pipeline::{AnimFormat, Event, Settings, Smoothing, Step};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--cli") {
        return cli(&args[1..]);
    }
    // Any other arguments are files/folders to queue in the GUI.
    app::run(args.into_iter().map(PathBuf::from).collect()).map_err(|e| anyhow::anyhow!("{e}"))
}

/// Runs `f` on SIGINT/SIGTERM so work can be cancelled cleanly (engine stopped, temp files
/// removed). A second signal exits immediately.
pub fn on_terminate(f: impl Fn() + Send + 'static) {
    use signal_hook::consts::{SIGINT, SIGTERM};
    let Ok(mut signals) = signal_hook::iterator::Signals::new([SIGINT, SIGTERM]) else { return };
    std::thread::spawn(move || {
        let mut seen = false;
        for _ in signals.forever() {
            if seen {
                std::process::exit(130);
            }
            seen = true;
            f();
        }
    });
}

const USAGE: &str = "usage: rimgup --cli [-m MODEL] [-g GIF_MODEL] [-s 2|3|4] [-o OUT_DIR] [--webp] \
[--smooth off|light|strong] [--overwrite] [--redraw | --edit INSTRUCTION] [--seed N] [--new-colors] [--no-upscale] FILES...
models: photo anime fast lite hifi remacri ultrasharp ultramix
--redraw cleans up stills with FLUX.2 Klein before upscaling; --edit follows an instruction (GIFs are not redrawn)\n--no-upscale saves the redraw itself";

fn parse_model(name: Option<&String>) -> Result<Model> {
    Ok(match name.map(String::as_str) {
        Some("photo") => Model::Photo,
        Some("anime") => Model::Anime,
        Some("fast") => Model::AnimeFast,
        Some("lite") => Model::Lite,
        Some("hifi") => Model::HighFidelity,
        Some("remacri") => Model::Remacri,
        Some("ultrasharp") => Model::UltraSharp,
        Some("ultramix") => Model::UltraMix,
        _ => bail!(USAGE),
    })
}

/// Headless mode: `rimgup --cli -m anime -s 2 -o out/ a.png b.gif`
fn cli(args: &[String]) -> Result<()> {
    let mut settings = Settings { skip_existing: true, ..Settings::default() };
    let mut files = Vec::new();
    let mut step = Step::Upscale;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-m" => settings.model = parse_model(it.next())?,
            "-g" => settings.gif_model = parse_model(it.next())?,
            "--webp" => settings.anim_format = AnimFormat::Webp,
            "--smooth" => {
                settings.gif_smoothing = match it.next().map(String::as_str) {
                    Some("off") => Smoothing::Off,
                    Some("light") => Smoothing::Light,
                    Some("strong") => Smoothing::Strong,
                    _ => bail!(USAGE),
                }
            }
            "-s" => settings.scale = it.next().and_then(|s| s.parse().ok()).filter(|s| (2..=4).contains(s)).ok_or_else(|| anyhow::anyhow!(USAGE))?,
            "-o" => settings.out_dir = it.next().map(PathBuf::from),
            "--redraw" => settings.redraw.enabled = true,
            "--edit" => {
                settings.redraw.enabled = true;
                settings.redraw.mode = redraw::Mode::Edit;
                settings.redraw.prompt = it.next().filter(|p| !p.trim().is_empty()).cloned().ok_or_else(|| anyhow::anyhow!(USAGE))?;
            }
            "--seed" => settings.redraw.seed = it.next().and_then(|s| s.parse().ok()).ok_or_else(|| anyhow::anyhow!(USAGE))?,
            "--no-upscale" => step = Step::Redraw,
            "--new-colors" => settings.redraw.keep_colors = false,
            "--overwrite" => settings.skip_existing = false,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            f => files.push(PathBuf::from(f)),
        }
    }
    if files.is_empty() || (step == Step::Redraw && !settings.redraw.enabled) {
        bail!(USAGE);
    }

    let engine = match Engine::locate() {
        Some(e) => e,
        None => {
            eprintln!("Downloading Real-ESRGAN engine to {} ...", engine::install_dir().display());
            Engine::install(|_| {})?
        }
    };
    for model in [settings.model, settings.gif_model] {
        if !engine.has_model(model) {
            eprintln!("Downloading model {} ...", model.label());
            engine.install_model(model, |_| {})?;
        }
    }
    pipeline::cleanup_stale_workdirs();
    let cancel = std::sync::Arc::new(AtomicBool::new(false));
    let flag = cancel.clone();
    on_terminate(move || {
        eprintln!("Stopping…");
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    if settings.redraw.enabled && redraw::Flux::locate().is_none() {
        eprintln!("Downloading the redraw model ({:.1} GB) ...", redraw::download_bytes() as f64 / 1e9);
        redraw::Flux::install(&cancel, |_| {})?;
    }
    let names: Vec<_> = files.iter().map(|p| p.display().to_string()).collect();
    let edits = std::sync::Arc::new(adjust::Edits::default());
    let items = files
        .into_iter()
        .enumerate()
        .map(|(id, path)| pipeline::WorkItem {
            id,
            path,
            edits: edits.clone(),
            overwrite: false,
            output: None,
            redrawn: None,
            source: None,
            step,
            redraw: settings.redraw.enabled,
            apply: false,
        })
        .collect();
    pipeline::run(&engine, items, &settings, &cancel, &|ev| match ev {
        Event::Done { id, output, size, secs } => {
            println!("ok    {} -> {} ({}x{}, {secs:.1}s)", names[id], output.display(), size.0, size.1)
        }
        Event::Skipped { id, output } => println!("skip  {} ({} exists)", names[id], output.display()),
        Event::Failed(id, e) => println!("FAIL  {}: {e}", names[id]),
        Event::Applied(..) | Event::Progress(..) | Event::Finished { .. } => {}
    });
    Ok(())
}
