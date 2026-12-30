//! Wrapper around the Real-ESRGAN ncnn-vulkan executable.
//!
//! The engine runs the Real-ESRGAN networks on any Vulkan GPU (AMD, NVIDIA or Intel),
//! so no ROCm/CUDA setup is needed. It is downloaded once into the user's data directory.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const BIN_NAME: &str = "realesrgan-ncnn-vulkan";
const RELEASE_URL: &str = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-ubuntu.zip";
const RELEASE_SHA256: &str = "e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96";

/// Extra models converted to ncnn by the Upscayl project, pinned to a known commit.
const EXTRA_MODELS_URL: &str =
    "https://raw.githubusercontent.com/upscayl/upscayl/e1aeaf1217b6061b4212b87c9fd421984f73e437/resources/models";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Model {
    Photo,
    Anime,
    AnimeFast,
    Lite,
    HighFidelity,
    Remacri,
    UltraSharp,
    UltraMix,
}

/// A downloadable model: file stem and SHA-256 of its `.param` and `.bin`.
pub struct ExtraModel {
    pub stem: &'static str,
    param_sha: &'static str,
    bin_sha: &'static str,
    pub size_mb: u32,
}

impl Model {
    pub const ALL: [Model; 8] = [
        Model::Photo,
        Model::Anime,
        Model::AnimeFast,
        Model::Lite,
        Model::HighFidelity,
        Model::Remacri,
        Model::UltraSharp,
        Model::UltraMix,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Model::Photo => "Real-ESRGAN Photo",
            Model::Anime => "Real-ESRGAN Anime",
            Model::AnimeFast => "AnimeVideo v3",
            Model::Lite => "Upscayl Lite",
            Model::HighFidelity => "High Fidelity",
            Model::Remacri => "Remacri",
            Model::UltraSharp => "UltraSharp",
            Model::UltraMix => "UltraMix Balanced",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Model::Photo => "Photos and real-world scenes. Smooths noise.",
            Model::Anime => "Art, anime, cartoons. Best choice for most GIFs.",
            Model::AnimeFast => "Very fast. Needs GIF smoothing on dithered GIFs.",
            Model::Lite => "Fast general model, tolerant of noise and dither.",
            Model::HighFidelity => "Keeps natural detail and texture in photos.",
            Model::Remacri => "Sharp, natural textures. Clean photos only.",
            Model::UltraSharp => "Maximum sharpness. Clean, high-quality sources.",
            Model::UltraMix => "Sharp but gentler than UltraSharp.",
        }
    }

    fn engine_name(self) -> &'static str {
        match self {
            Model::Photo => "realesrgan-x4plus",
            Model::Anime => "realesrgan-x4plus-anime",
            Model::AnimeFast => "realesr-animevideov3",
            other => other.extra().expect("extra model").stem,
        }
    }

    pub fn extra(self) -> Option<ExtraModel> {
        let (stem, param_sha, bin_sha, size_mb) = match self {
            Model::Lite => (
                "upscayl-lite-4x",
                "22174924330297357434ad21ed0af7f4b820008d2a502b492754d130d4142714",
                "85ee266b632a765a725425ba6a5620c088c8aa2939a03063b2d83b3462724cc1",
                3,
            ),
            Model::HighFidelity => (
                "high-fidelity-4x",
                "4576ed5c2fc5fa250d3c3d585ef02248f26abdfc1867088078f501fe71e5d61e",
                "8a135402b4f39286121b76abb47601a6b7b7e8d4f3e999a5aaa45ed277824fb4",
                33,
            ),
            Model::Remacri => (
                "remacri-4x",
                "859ecba5b3592ecf3e76c93bed65e9f627b5236dd696aae5a84ecf8c93ab65ce",
                "a43be595c0d743314c30b50fe7ef188be0c61cc55c46ce81adb79ba4b3c3fb7a",
                33,
            ),
            Model::UltraSharp => (
                "ultrasharp-4x",
                "0136ca83686809a8f17f7111f11b951e8db93610e24b7f4137c9ffe4dbc4a806",
                "fb3e279d40d4cddb44db4e684d59e68d0aa39852c8cc14dc3f23ccc7e6eee9c1",
                33,
            ),
            Model::UltraMix => (
                "ultramix-balanced-4x",
                "859ecba5b3592ecf3e76c93bed65e9f627b5236dd696aae5a84ecf8c93ab65ce",
                "171cae5968485d366b4fb575d232f98d117d94b766b15f22849cfccde40d2050",
                33,
            ),
            _ => return None,
        };
        Some(ExtraModel { stem, param_sha, bin_sha, size_mb })
    }

    /// The scale the network actually runs at for a requested output scale.
    /// Only AnimeVideo v3 has native 2x/3x variants; the rest run at 4x and are resampled down.
    pub fn native_scale(self, requested: u32) -> u32 {
        match self {
            Model::AnimeFast => requested.clamp(2, 4),
            _ => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Engine {
    pub bin: PathBuf,
    pub models: PathBuf,
}

#[derive(Clone, Debug)]
pub struct RunOptions {
    pub model: Model,
    pub scale: u32,
    /// `None` lets the engine pick the default GPU.
    pub gpu: Option<u32>,
    /// 0 = automatic.
    pub tile: u32,
    pub tta: bool,
}

pub fn install_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("rimgup")
        .join("engine")
}

impl Engine {
    /// Finds an installed engine: `$RIMGUP_ENGINE`, the user data dir, or next to the executable.
    pub fn locate() -> Option<Engine> {
        let mut candidates = Vec::new();
        if let Some(dir) = std::env::var_os("RIMGUP_ENGINE") {
            candidates.push(PathBuf::from(dir));
        }
        candidates.push(install_dir());
        if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
            candidates.push(dir.join("engine"));
            candidates.push(dir);
        }
        candidates.push(PathBuf::from("/usr/share/realesrgan-ncnn-vulkan"));

        candidates.into_iter().find_map(|dir| {
            let models = dir.join("models");
            let bin = [dir.join(BIN_NAME), PathBuf::from("/usr/bin").join(BIN_NAME)]
                .into_iter()
                .find(|b| b.is_file())?;
            models
                .join("realesrgan-x4plus.param")
                .is_file()
                .then_some(Engine { bin, models })
        })
    }

    /// Downloads and unpacks the engine. `progress` receives a fraction in 0..=1.
    pub fn install(progress: impl Fn(f32)) -> Result<Engine> {
        let dir = install_dir();
        std::fs::create_dir_all(dir.join("models"))?;

        let data = download(RELEASE_URL, |p| progress(p * 0.95))?;
        check_sha(&data, RELEASE_SHA256)?;

        let mut zip = zip::ZipArchive::new(std::io::Cursor::new(data))?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            let Some(name) = entry.enclosed_name() else { continue };
            let dest = if name.file_name().is_some_and(|f| f == BIN_NAME) {
                dir.join(BIN_NAME)
            } else if name.parent().and_then(Path::file_name).is_some_and(|p| p == "models") {
                dir.join("models").join(name.file_name().unwrap())
            } else {
                continue;
            };
            let mut out = std::fs::File::create(&dest)?;
            std::io::copy(&mut entry, &mut out)?;
            out.flush()?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir.join(BIN_NAME), std::fs::Permissions::from_mode(0o755))?;
        }
        progress(1.0);
        Engine::locate().ok_or_else(|| anyhow!("engine was unpacked but could not be found"))
    }

    pub fn has_model(&self, model: Model) -> bool {
        // Built-in models ship with the engine (AnimeVideo v3 is split into -x2/-x3/-x4 files).
        model.extra().is_none()
            || self.models.join(format!("{}.param", model.engine_name())).is_file()
            && self.models.join(format!("{}.bin", model.engine_name())).is_file()
    }

    /// Downloads an extra model into the models folder. `progress` receives 0..=1.
    pub fn install_model(&self, model: Model, progress: impl Fn(f32)) -> Result<()> {
        let Some(extra) = model.extra() else { return Ok(()) };
        let files = [("param", extra.param_sha), ("bin", extra.bin_sha)];
        let mut staged = Vec::new();
        for (i, (ext, sha)) in files.iter().enumerate() {
            let url = format!("{EXTRA_MODELS_URL}/{}.{ext}", extra.stem);
            let data = download(&url, |p| progress((i as f32 + p) / files.len() as f32))?;
            check_sha(&data, sha)?;
            let tmp = self.models.join(format!(".{}.{ext}.part", extra.stem));
            std::fs::write(&tmp, &data)?;
            staged.push((tmp, self.models.join(format!("{}.{ext}", extra.stem))));
        }
        for (tmp, dest) in staged {
            std::fs::rename(tmp, dest)?;
        }
        Ok(())
    }

    /// Lists the Vulkan GPUs the engine can see, as `(id, name)`.
    pub fn list_gpus(&self) -> Vec<(u32, String)> {
        let mut cmd = Command::new(&self.bin);
        cmd.args(["-i", "/nonexistent-rimgup-probe.png", "-o", "/nonexistent-rimgup-probe-out.png"])
            .stdin(Stdio::null());
        kill_with_parent(&mut cmd);
        let Ok(out) = cmd.output()
        else {
            return Vec::new();
        };
        let text = String::from_utf8_lossy(&out.stderr);
        let mut gpus: Vec<(u32, String)> = Vec::new();
        for line in text.lines() {
            let Some(rest) = line.strip_prefix('[') else { continue };
            let Some(end) = rest.find(']') else { continue };
            let inner = &rest[..end];
            let Some((id, name)) = inner.split_once(' ') else { continue };
            let Ok(id) = id.parse() else { continue };
            if !gpus.iter().any(|(g, _)| *g == id) {
                gpus.push((id, name.to_string()));
            }
        }
        gpus
    }

    fn command(&self, input: &Path, output: &Path, opts: &RunOptions) -> Command {
        let mut cmd = Command::new(&self.bin);
        cmd.arg("-i").arg(input).arg("-o").arg(output);
        cmd.arg("-m").arg(&self.models);
        cmd.args(["-n", opts.model.engine_name()]);
        cmd.args(["-s", &opts.model.native_scale(opts.scale).to_string()]);
        cmd.args(["-t", &opts.tile.to_string()]);
        cmd.args(["-f", "png"]);
        if let Some(gpu) = opts.gpu {
            cmd.args(["-g", &gpu.to_string()]);
        }
        if opts.tta {
            cmd.arg("-x");
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        kill_with_parent(&mut cmd);
        cmd
    }

    /// Upscales every image in `input_dir` into `output_dir` (as `<stem>.png`) and returns the
    /// engine log.
    ///
    /// `progress` is polled periodically with the number of finished output files.
    pub fn run_dir(
        &self,
        input_dir: &Path,
        output_dir: &Path,
        opts: &RunOptions,
        cancel: &AtomicBool,
        mut progress: impl FnMut(usize),
    ) -> Result<String> {
        std::fs::create_dir_all(output_dir)?;
        let mut child = self.command(input_dir, output_dir, opts).spawn().context("starting Real-ESRGAN")?;
        let stderr = collect_stderr(&mut child);
        let mut last = usize::MAX;
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                bail!("cancelled");
            }
            let done = std::fs::read_dir(output_dir).map(|d| d.count()).unwrap_or(0);
            if done != last {
                progress(done);
                last = done;
            }
            if let Some(status) = child.try_wait()? {
                let log = stderr.join().unwrap_or_default();
                if !status.success() {
                    bail!("Real-ESRGAN exited with {status}: {}", error_lines(&log));
                }
                progress(std::fs::read_dir(output_dir).map(|d| d.count()).unwrap_or(0));
                return Ok(log);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

fn download(url: &str, progress: impl Fn(f32)) -> Result<Vec<u8>> {
    let mut resp = ureq::get(url).call().with_context(|| format!("downloading {url}"))?;
    let total = resp.body().content_length().unwrap_or(0);
    let mut reader = resp.body_mut().as_reader();
    let mut data = Vec::with_capacity(total as usize);
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
        if total > 0 {
            progress((data.len() as f32 / total as f32).min(1.0));
        }
    }
    Ok(data)
}

fn check_sha(data: &[u8], expected: &str) -> Result<()> {
    let hex: String = Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect();
    if hex != expected {
        bail!("download checksum mismatch (expected {expected}, got {hex})");
    }
    Ok(())
}

/// Makes the kernel kill the engine if rimgup dies for any reason (crash, SIGKILL, closed
/// terminal), so it can never linger holding the GPU and VRAM.
pub fn kill_with_parent(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        let parent = std::process::id() as libc::pid_t;
        // SAFETY: only async-signal-safe calls between fork and exec.
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // The parent may have died before prctl took effect.
                if libc::getppid() != parent {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cmd;
}

/// Drains stderr on a thread so the child never blocks on a full pipe.
fn collect_stderr(child: &mut Child) -> std::thread::JoinHandle<String> {
    let stderr = child.stderr.take().expect("stderr is piped");
    std::thread::spawn(move || {
        let mut log = String::new();
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            log.push_str(&line);
            log.push('\n');
        }
        log
    })
}

/// Picks the interesting lines out of the engine log (drops GPU info and percentages).
pub fn error_lines(log: &str) -> String {
    log.lines()
        .filter(|l| !l.starts_with('[') && !l.ends_with('%') && !l.trim().is_empty())
        .collect::<Vec<_>>()
        .join("; ")
}
