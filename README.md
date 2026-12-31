<div align="center">

<img src="assets/icon.png" width="128" alt="rimgup logo">

# rimgup

**Upscale, generate, redraw and adjust images and GIFs on your own GPU.**

Written in Rust. No Python, CUDA or ROCm, no account and no cloud.

</div>

![The Adjust tab, comparing a photo before and after the Cinematic style](assets/screenshot-adjust.png)

## Features

- **Upscale** images and animated GIFs 2×, 3× or 4× with Real-ESRGAN and other models. Queue whole folders at once.
- **Generate** images from text with FLUX.2 Klein 4B, in five shapes and up to eight at a time.
- **Redraw** blurry or damaged pictures, or describe a change such as "make it golden hour".
- **Adjust** with one-click styles and colour tones, plus levels, curves, noise reduction, sharpening and more, before or after upscaling.
- **Preview live** with a before/after slider, then apply or export from any tab.
- **Spell check** in the prompt boxes, fully offline.
- **Two themes:** Midnight, and a green-on-black Terminal.

![The Generate tab, with an oil painting of a lighthouse made from text](assets/screenshot-generate.png)

## Requirements

- 64-bit Linux on x86-64, with glibc 2.29 or newer (such as Ubuntu 20.04). Generate and Redraw need glibc 2.38 or newer (such as Ubuntu 24.04, Debian 13 or Fedora 39)
- A GPU with a Vulkan driver (AMD, NVIDIA or Intel)
- [Rust](https://rustup.rs) 1.95 or newer and a C compiler, to build it

Generate and Redraw use a larger model:

| | |
|---|---|
| Download | 7.2 GB, once |
| GPU memory | about 5–7 GB while working |
| Speed | about 8 seconds per 1-megapixel image |

These were measured on a Radeon RX 7800 XT with 16 GB, the only card tested so far. Other GPUs will differ.

## Install

```sh
git clone https://github.com/cjRem44x/rimgup.git
cd rimgup
./install.sh
```

This builds rimgup and installs it to `~/.local`, with its icon and an app menu entry. Set `PREFIX` to install somewhere else. `./install.sh --uninstall` removes it again.

To try it without installing, run `cargo run --release`. Build it on the system you'll use it on, because a copy built on a newer distro may not start on an older one.

Windows, macOS and ARM aren't supported yet.

The upscaling engine and the image model aren't included. rimgup offers to download each one the first time you need it, and checks that the files are intact.

**Optional extras**

- A Hunspell dictionary, such as `hunspell-en_us`, turns on spell check.
- The BigBlueTerm437 Nerd Font gives the Terminal theme its full look.

## Use

1. Drop images, GIFs or folders on the window. You can also pass them on the command line: `rimgup photo.jpg folder/`
2. Pick a tab and change what you like. The preview follows along.
3. Finish in one of three ways:
   - **Apply to image** makes the result the current image, so the next tab builds on it.
   - **Export** saves the current tab's result, without upscaling unless you're on the Upscale tab.
   - **Upscale** runs the whole queue.

Upscaled images are saved as new files next to the originals, so `photo.jpg` becomes `photo_x4.jpg`. You can choose an output folder instead.

Generated images and applied changes stay in memory until you export or upscale them. rimgup asks before discarding any.

### Upscaling models

| Model | `-m` name | Best for |
|---|---|---|
| Real-ESRGAN Photo | `photo` | Photos and real scenes. Smooths noise |
| Real-ESRGAN Anime | `anime` | Art, cartoons and most GIFs |
| AnimeVideo v3 | `fast` | Speed. Dithered GIFs need smoothing |
| Upscayl Lite | `lite` | Fast general use, copes with noise |
| High Fidelity | `hifi` | Keeping natural detail in photos |
| Remacri | `remacri` | Sharp textures from clean photos |
| UltraSharp | `ultrasharp` | Maximum sharpness from clean sources |
| UltraMix Balanced | `ultramix` | Sharp, but gentler than UltraSharp |

## Command line

Add `--cli` to work without a window:

```sh
# Upscale 2x into a folder
rimgup --cli -m photo -s 2 -o out/ photo.jpg

# Upscale a GIF and save it as an animated WebP
rimgup --cli -g anime --webp animation.gif

# Clean up an old scan, then upscale it
rimgup --cli --redraw scan.jpg

# Change an image without upscaling it
rimgup --cli --edit "make it golden hour" --no-upscale photo.jpg

# Create four images from text
rimgup --cli --generate "a red fox in fresh snow" --shape 16:9 --count 4 -o out/
```

| Option | Meaning |
|---|---|
| `-m`, `-g` | Model for still images, and for GIFs |
| `-s 2\|3\|4` | Scale. The default is 4 |
| `-o DIR` | Output folder |
| `--webp` | Save animations as WebP instead of GIF |
| `--smooth off\|light\|strong` | GIF smoothing |
| `--overwrite` | Replace results that already exist |
| `--redraw`, `--edit TEXT` | Redraw stills first. GIFs are only upscaled |
| `--new-colors` | Let a redraw change the colours |
| `--no-upscale` | Save the redraw itself |
| `--generate TEXT` | Create images from text |
| `--shape`, `--count` | Shape (`1:1`, `3:2`, `16:9`, `2:3`, `9:16`) and number of images |
| `--seed N` | The same seed and settings repeat a result |

In this mode, missing engines and models are downloaded without asking. The exit code is 0 when everything worked and 1 if any file failed.

## Privacy

Everything runs on your computer. The only network use is downloading the engines and models from GitHub and Hugging Face. There is no telemetry, and your images and prompts are never uploaded.

Prompts and edits aren't saved to disk. Your settings, and any words you add to the spelling dictionary, are kept in `~/.local/share/rimgup` with the engines and models.

GPU memory is freed after every job, on cancel and when the app closes.

## Good to know

- Redraw works at about one megapixel, so large, detailed photos lose real detail. It can also change faces, text and small features.
- Generated text is good for short titles and unreliable for small print.
- On Wayland, rimgup runs through XWayland so that drag and drop works. Set `RIMGUP_WAYLAND=1` for native Wayland.

## Development

```sh
cargo test
cargo run -- photo.jpg
```

| File | What it does |
|---|---|
| `src/app.rs` | The window: tabs, queue and previews |
| `src/pipeline.rs` | Runs jobs and reads and writes files |
| `src/engine.rs` | Real-ESRGAN: download, models and running it |
| `src/redraw.rs` | FLUX.2 Klein: generate and redraw |
| `src/adjust.rs` | Photo adjustments, styles and colour tones |
| `src/animenc.rs` | GIF and WebP encoding |
| `src/spell.rs` | Spell check |
| `src/theme.rs` | Themes |

## Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and its ncnn Vulkan build
- Extra upscaling models converted by [Upscayl](https://github.com/upscayl/upscayl)
- [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs, run with [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
- [egui](https://github.com/emilk/egui) for the interface

## License

rimgup is released under the [MIT License](LICENSE). The engines and models it downloads have their own licences, so check those before using results commercially.
