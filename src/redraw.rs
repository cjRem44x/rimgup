//! Text-to-image and generative redraw with FLUX.2 Klein 4B, run through stable-diffusion.cpp.
//!
//! Like the upscaler it is a separate Vulkan program that is started per image and exits when it
//! is done, so its RAM and VRAM are always released.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use image::RgbaImage;
use image::imageops::{FilterType, resize};
use sha2::{Digest, Sha256};

use crate::adjust;
use crate::engine::{Engine, kill_with_parent};

const BIN_NAME: &str = "sd-cli";
const STEPS: u32 = 4;
/// Pixels Klein works at. It shrinks larger references to this size anyway.
const AREA: f64 = 1024.0 * 1024.0;
const MAX_SIDE: f64 = 2048.0;

const RESTORE_PROMPT: &str = "Restore this image to a clean, sharp, high-resolution version. Remove blur, noise and \
compression artifacts. Keep the composition, identity, colors, lighting and every object exactly the same.";

struct Asset {
    /// Path below the install folder. The release archive is unpacked and then deleted.
    file: &'static str,
    url: &'static str,
    sha: &'static str,
    size: u64,
}

const RELEASE: Asset = Asset {
    file: "sd-cli.zip",
    url: "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1352-400a530/sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
    sha: "62a5d3f3913ec80cda499c2d2bd52e6d2e49eff6aa021dfbb2a5aa2bb8193d61",
    size: 40653433,
};
const DIFFUSION: Asset = Asset {
    file: "models/flux-2-klein-4b-Q8_0.gguf",
    url: "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/3b1f5a9dc3abb32238b053aeb3d823c30afdacbd/flux-2-klein-4b-Q8_0.gguf",
    sha: "0bba6951258ec8f92d51114a8fa13e66828297bfff58a738f52729b3ef66fa28",
    size: 4_300_629_440,
};
const TEXT_ENCODER: Asset = Asset {
    file: "models/Qwen3-4B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf",
    sha: "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a",
    size: 2_497_281_312,
};
const VAE: Asset = Asset {
    file: "models/flux2-vae.safetensors",
    url: "https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/5b3abca5c0dc1ecd4eaf3340868d09063fc1c965/split_files/vae/flux2-vae.safetensors",
    sha: "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
    size: 336_211_292,
};
const MODELS: [&Asset; 3] = [&DIFFUSION, &TEXT_ENCODER, &VAE];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Clean up the image without changing what it shows.
    Restore,
    /// Follow the user's instruction.
    Edit,
}

/// Redraw choices. Kept in memory only, so every launch starts with redraw off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Redraw stills as part of upscaling.
    pub enabled: bool,
    pub mode: Mode,
    pub prompt: String,
    /// Restore only: take broad colour and brightness from the source.
    pub keep_colors: bool,
    pub seed: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options { enabled: false, mode: Mode::Restore, prompt: String::new(), keep_colors: true, seed: 42 }
    }
}

impl Options {
    fn prompt(&self) -> &str {
        match self.mode {
            Mode::Restore => RESTORE_PROMPT,
            Mode::Edit => self.prompt.trim(),
        }
    }

    pub fn missing_prompt(&self) -> bool {
        self.prompt().is_empty()
    }

    fn matches_colors(&self) -> bool {
        self.mode == Mode::Restore && self.keep_colors
    }

    /// File name part for these options (`_redraw-1a2b`), so results made with other prompts or
    /// seeds are neither overwritten nor mistaken for this one.
    pub fn tag(&self) -> String {
        let name = match self.mode {
            Mode::Restore => "redraw",
            Mode::Edit => "edit",
        };
        let hash = Sha256::digest(format!("{}\0{}\0{}", self.prompt(), self.seed, self.matches_colors()));
        format!("_{name}-{:02x}{:02x}", hash[0], hash[1])
    }

    /// The tag for upscaled files: empty unless images are redrawn before upscaling.
    pub fn suffix(&self) -> String {
        if self.enabled { self.tag() } else { String::new() }
    }
}

/// Shape of a generated image, always about one megapixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Square,
    Landscape,
    Wide,
    Portrait,
    Tall,
}

impl Shape {
    pub const ALL: [Shape; 5] = [Shape::Square, Shape::Landscape, Shape::Wide, Shape::Portrait, Shape::Tall];

    pub fn label(self) -> &'static str {
        match self {
            Shape::Square => "1:1",
            Shape::Landscape => "3:2",
            Shape::Wide => "16:9",
            Shape::Portrait => "2:3",
            Shape::Tall => "9:16",
        }
    }

    pub fn size(self) -> (u32, u32) {
        match self {
            Shape::Square => (1024, 1024),
            Shape::Landscape => (1248, 832),
            Shape::Wide => (1360, 768),
            Shape::Portrait => (832, 1248),
            Shape::Tall => (768, 1360),
        }
    }
}

/// One image to create from text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generate {
    pub prompt: String,
    pub shape: Shape,
    pub seed: u32,
}

impl Generate {
    /// File name for the result. The same settings always give the same image and name; the
    /// prompt itself is not revealed.
    pub fn file_name(&self) -> String {
        let hash = Sha256::digest(format!("{}\0{:?}\0{}", self.prompt.trim(), self.shape, self.seed));
        format!("generated-{:02x}{:02x}{:02x}.png", hash[0], hash[1], hash[2])
    }
}

#[derive(Clone, Debug)]
pub struct Flux {
    dir: PathBuf,
}

fn install_dir() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("rimgup").join("flux")
}

/// Size of the complete download.
pub fn download_bytes() -> u64 {
    RELEASE.size + MODELS.iter().map(|a| a.size).sum::<u64>()
}

impl Flux {
    pub fn locate() -> Option<Flux> {
        let dir = install_dir();
        (dir.join("bin").join(BIN_NAME).is_file() && MODELS.iter().all(|a| dir.join(a.file).is_file())).then_some(Flux { dir })
    }

    /// Downloads whatever is missing. Interrupted downloads resume on the next call.
    pub fn install(cancel: &AtomicBool, progress: impl Fn(f32)) -> Result<Flux> {
        let dir = install_dir();
        std::fs::create_dir_all(dir.join("models"))?;
        let total = download_bytes() as f32;
        let mut before = 0;
        let have_bin = dir.join("bin").join(BIN_NAME).is_file();
        for asset in std::iter::once(&RELEASE).chain(MODELS) {
            let dest = dir.join(asset.file);
            let done = if std::ptr::eq(asset, &RELEASE) { have_bin } else { dest.is_file() };
            if !done {
                fetch(asset, &dest, cancel, |n| progress((before + n) as f32 / total))?;
                if dest.extension().is_some_and(|e| e == "zip") {
                    unpack(&dest, &dir)?;
                    std::fs::remove_file(&dest)?;
                }
            }
            before += asset.size;
            progress(before as f32 / total);
        }
        Flux::locate().ok_or_else(|| anyhow!("the redraw model was downloaded but could not be found"))
    }

    /// The device to pass to stable-diffusion.cpp for the upscaler's GPU `gpu`. The two programs
    /// may number GPUs differently, so they are matched by name.
    pub fn device_for(&self, engine: &Engine, gpu: Option<u32>) -> Result<Option<String>> {
        let Some(id) = gpu else { return Ok(None) };
        let gpus = engine.list_gpus();
        let name = &gpus.iter().find(|g| g.0 == id).context("the selected GPU was not found")?.1;
        // Which one of several identical cards it is.
        let nth = gpus.iter().filter(|g| g.0 < id && g.1 == *name).count();
        let mut cmd = Command::new(self.dir.join("bin").join(BIN_NAME));
        cmd.arg("--list-devices").stdin(Stdio::null());
        kill_with_parent(&mut cmd);
        let out = cmd.output().context("starting the redraw engine")?;
        find_device(&String::from_utf8_lossy(&out.stdout), name, nth)
            .map(Some)
            .with_context(|| format!("the redraw engine can't use {name}; set GPU to Auto"))
    }

    /// Creates an image from text alone. `work` is an existing scratch folder. Blocks until the
    /// engine has exited.
    pub fn generate(&self, spec: &Generate, device: Option<&str>, work: &Path, cancel: &AtomicBool, progress: impl Fn(f32)) -> Result<RgbaImage> {
        if spec.prompt.trim().is_empty() {
            bail!("describe the image first");
        }
        let output = work.join("generated.png");
        let _ = std::fs::remove_file(&output);
        run(self.command(spec.prompt.trim(), spec.shape.size(), spec.seed, device, &output), cancel, progress)?;
        Ok(image::open(&output).context("the image engine produced no image")?.into_rgba8())
    }

    fn command(&self, prompt: &str, (w, h): (u32, u32), seed: u32, device: Option<&str>, output: &Path) -> Command {
        let mut cmd = Command::new(self.dir.join("bin").join(BIN_NAME));
        cmd.arg("--diffusion-model").arg(self.dir.join(DIFFUSION.file));
        cmd.arg("--llm").arg(self.dir.join(TEXT_ENCODER.file));
        cmd.arg("--vae").arg(self.dir.join(VAE.file));
        cmd.arg("-o").arg(output);
        cmd.args(["-p", prompt]);
        cmd.args(["-W", &w.to_string(), "-H", &h.to_string()]);
        cmd.args(["--steps", &STEPS.to_string(), "--seed", &seed.to_string()]);
        cmd.args(["--cfg-scale", "1.0", "--sampling-method", "euler"]);
        // Only the part in use sits in VRAM. Metadata would embed the prompt in the file.
        cmd.args(["--offload-to-cpu", "--disable-image-metadata"]);
        if let Some(d) = device {
            cmd.args(["--backend", d]);
        }
        cmd
    }

    /// Redraws `img` at about one megapixel with the same shape. `work` is an existing scratch
    /// folder. Blocks until the engine has exited.
    pub fn redraw(
        &self,
        img: &RgbaImage,
        opts: &Options,
        device: Option<&str>,
        work: &Path,
        cancel: &AtomicBool,
        progress: impl Fn(f32),
    ) -> Result<RgbaImage> {
        if opts.missing_prompt() {
            bail!("enter an edit instruction first");
        }
        let (w, h) = work_size(img.width(), img.height());
        // Klein works in plain RGB: put the image on white and give it its alpha back afterwards.
        let source = resize(img, w, h, FilterType::Lanczos3);
        let flat = image::RgbImage::from_fn(w, h, |x, y| {
            let [r, g, b, a] = source.get_pixel(x, y).0.map(u32::from);
            image::Rgb([r, g, b].map(|c| ((c * a + 255 * (255 - a) + 127) / 255) as u8))
        });
        let (input, output) = (work.join("redraw-in.png"), work.join("redraw-out.png"));
        flat.save(&input)?;
        let _ = std::fs::remove_file(&output);

        let mut cmd = self.command(opts.prompt(), (w, h), opts.seed, device, &output);
        cmd.arg("-r").arg(&input);
        run(cmd, cancel, progress)?;

        let mut out = image::open(&output).context("the redraw engine produced no image")?.into_rgba8();
        if out.dimensions() != (w, h) {
            out = resize(&out, w, h, FilterType::Lanczos3);
        }
        if opts.matches_colors() {
            adjust::match_colors(&mut out, &image::DynamicImage::ImageRgb8(flat).into_rgba8());
        }
        for (o, s) in out.pixels_mut().zip(source.pixels()) {
            o.0[3] = s.0[3];
        }
        Ok(out)
    }
}

/// Runs the engine to completion, or kills it when cancelled.
fn run(mut cmd: Command, cancel: &AtomicBool, progress: impl Fn(f32)) -> Result<()> {
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    kill_with_parent(&mut cmd);
    let mut child = cmd.spawn().context("starting the redraw engine")?;
    let log = Arc::new(Mutex::new(String::new()));
    let step = Arc::new(AtomicU32::new(0));
    let readers = [
        watch(child.stdout.take().expect("stdout is piped"), &log, &step),
        watch(child.stderr.take().expect("stderr is piped"), &log, &step),
    ];
    let mut last = u32::MAX;
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("cancelled");
        }
        let now = step.load(Ordering::Relaxed);
        if now != last {
            last = now;
            progress(0.1 + 0.8 * now as f32 / STEPS as f32);
        }
        if let Some(status) = child.try_wait()? {
            break status;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    for r in readers {
        let _ = r.join();
    }
    if !status.success() {
        let log = log.lock().map(|l| l.clone()).unwrap_or_default();
        bail!("the redraw engine exited with {status}: {}", error_lines(&log));
    }
    progress(1.0);
    Ok(())
}

/// Collects engine output on a thread and tracks the sampling step.
fn watch(mut pipe: impl Read + Send + 'static, log: &Arc<Mutex<String>>, step: &Arc<AtomicU32>) -> std::thread::JoinHandle<()> {
    let (log, step) = (log.clone(), step.clone());
    std::thread::spawn(move || {
        let mut line = Vec::new();
        let mut buf = [0u8; 4096];
        while let Ok(n) = pipe.read(&mut buf) {
            if n == 0 {
                break;
            }
            for &b in &buf[..n] {
                // Progress bars redraw one line: a carriage return, the bar, then an escape code.
                if !matches!(b, b'\n' | b'\r' | 0x1b) {
                    line.push(b);
                    continue;
                }
                let text = String::from_utf8_lossy(&line).into_owned();
                line.clear();
                if let Some(s) = parse_step(&text) {
                    step.store(s, Ordering::Relaxed);
                } else if text != "[K"
                    && let Ok(mut log) = log.lock()
                {
                    log.push_str(&text);
                    log.push('\n');
                }
            }
        }
    })
}

/// Reads the step out of a sampling bar such as `|====>   | 2/4 - 2.48s/it`.
fn parse_step(line: &str) -> Option<u32> {
    let (count, _) = line.rsplit_once('|')?.1.trim().split_once(" - ")?;
    let (n, total) = count.split_once('/')?;
    (total.trim().parse() == Ok(STEPS)).then(|| n.trim().parse().ok())?
}

fn find_device(list: &str, name: &str, nth: usize) -> Option<String> {
    list.lines().filter_map(|l| l.split_once('\t')).filter(|(_, n)| n.trim() == name).nth(nth).map(|(d, _)| d.trim().to_string())
}

fn error_lines(log: &str) -> String {
    let errors: Vec<&str> = log.lines().filter(|l| l.starts_with("[E]")).collect();
    if !errors.is_empty() {
        return errors.join("; ");
    }
    let tail: Vec<&str> = log.lines().rev().filter(|l| !l.trim().is_empty()).take(3).collect();
    tail.into_iter().rev().collect::<Vec<_>>().join("; ")
}

/// About one megapixel in the shape of `w`×`h`, in the multiples of 16 the model needs.
fn work_size(w: u32, h: u32) -> (u32, u32) {
    let (w, h) = (w.max(1) as f64, h.max(1) as f64);
    let k = (AREA / (w * h)).sqrt().min(MAX_SIDE / w.max(h));
    let round = |v: f64| ((v * k / 16.0).round() as u32).max(4) * 16;
    (round(w), round(h))
}

/// Streams a file to disk, continuing a partial download, and moves it into place once its
/// checksum matches. `progress` receives the bytes on disk.
fn fetch(asset: &Asset, dest: &Path, cancel: &AtomicBool, progress: impl Fn(u64)) -> Result<()> {
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(&part)?;
    let mut have = file.metadata()?.len();
    if have > asset.size {
        file.set_len(0)?;
        have = 0;
    }
    if have < asset.size {
        let mut req = ureq::get(asset.url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        let mut resp = req.call().with_context(|| format!("downloading {}", asset.url))?;
        if have > 0 && resp.status().as_u16() != 206 {
            // The server sent the whole file.
            file.set_len(0)?;
            have = 0;
        }
        let mut reader = resp.body_mut().as_reader();
        let mut buf = vec![0u8; 1 << 18];
        let mut reported = 0;
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            have += n as u64;
            if have - reported >= 4 << 20 {
                reported = have;
                progress(have);
            }
        }
        if have < asset.size {
            bail!("the download was interrupted; try again to resume it");
        }
    }
    file.seek(SeekFrom::Start(0))?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if hex != asset.sha {
        let _ = std::fs::remove_file(&part);
        bail!("download checksum mismatch for {} (expected {}, got {hex})", asset.file, asset.sha);
    }
    file.sync_all()?;
    std::fs::rename(&part, dest)?;
    Ok(())
}

/// Unpacks the engine into `dir/bin`, moving it into place only when it is complete.
fn unpack(zip: &Path, dir: &Path) -> Result<()> {
    let (tmp, bin) = (dir.join("bin.part"), dir.join("bin"));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;
    zip::ZipArchive::new(std::fs::File::open(zip)?)?.extract(&tmp)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(tmp.join(BIN_NAME), std::fs::Permissions::from_mode(0o755))?;
    }
    let _ = std::fs::remove_dir_all(&bin);
    std::fs::rename(&tmp, &bin)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_sizes_fit_the_model() {
        assert_eq!(work_size(179, 179), (1024, 1024));
        assert_eq!(work_size(448, 640), (864, 1216));
        for (w, h) in [(1, 1), (6000, 4000), (10_000, 10), (3, 5000)] {
            let (a, b) = work_size(w, h);
            assert!(a % 16 == 0 && b % 16 == 0 && a >= 64 && b >= 64 && a.max(b) <= 2048, "{w}x{h} -> {a}x{b}");
        }
    }

    #[test]
    fn reads_engine_output() {
        assert_eq!(parse_step("  |=========>    | 2/4 -   2.48s/it"), Some(2));
        assert_eq!(parse_step("  |====| 26/108 -   7.57MB/s"), None);
        assert_eq!(parse_step("[I] sampling started"), None);
        let list = "Vulkan0\tCard A\nVulkan1\tCard B\nVulkan2\tCard A\nCPU\tCard A cpu\n";
        assert_eq!(find_device(list, "Card A", 1).as_deref(), Some("Vulkan2"));
        assert_eq!(find_device(list, "Card C", 0), None);
    }

    #[test]
    fn generated_images_have_valid_sizes_and_names() {
        for shape in Shape::ALL {
            let (w, h) = shape.size();
            assert!(w % 16 == 0 && h % 16 == 0 && (900_000..=1_100_000).contains(&(w * h)), "{shape:?}");
        }
        let a = Generate { prompt: "a cat".into(), shape: Shape::Square, seed: 1 };
        assert_eq!(a.file_name(), a.clone().file_name());
        assert_ne!(a.file_name(), Generate { seed: 2, ..a.clone() }.file_name());
        assert_ne!(a.file_name(), Generate { shape: Shape::Wide, ..a.clone() }.file_name());
    }

    #[test]
    fn suffix_tracks_options() {
        let mut o = Options::default();
        assert_eq!(o.suffix(), "");
        o.enabled = true;
        let a = o.suffix();
        o.seed += 1;
        assert!(a.starts_with("_redraw-") && a != o.suffix());
        o.mode = Mode::Edit;
        assert!(o.missing_prompt());
        o.prompt = "make it night".into();
        assert!(o.suffix().starts_with("_edit-") && !o.missing_prompt());
    }
}
