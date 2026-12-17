<img src="assets/icon.svg" width="64" height="64" alt="">

# mpv-VSR

NVIDIA RTX Video Super Resolution for mpv on Linux. It upscales whatever you
play to the exact size of the mpv window, in real time, on the GPU.

It works with an unmodified mpv: a small native VapourSynth plugin runs NVIDIA's
VSR model, and an mpv script puts it in the video chain when it is useful.
Python packages, the CUDA toolkit and an NGC account are not needed.

## Requirements

- x86_64 Linux, NVIDIA RTX GPU (20 series or newer)
- NVIDIA driver 570.190+, 580.82+ or 590.44+
- mpv built with VapourSynth support, and VapourSynth with its headers
- `gcc` or `clang`, `make`, `pkg-config`, `curl`, `unzip`

On Arch-based systems: `sudo pacman -S --needed mpv vapoursynth base-devel curl unzip`

## Install

```sh
./install.sh
```

This builds the plugin and downloads NVIDIA's libraries (423 MB, of which 170 MB
are kept) from NVIDIA's package index. Everything goes into your home directory:

| What | Where |
|---|---|
| plugin and NVIDIA libraries | `~/.local/share/mpv-vsr/` |
| mpv script | `~/.config/mpv/scripts/vsr.lua` |
| settings | `~/.config/mpv/script-opts/vsr.conf` |

`./install.sh --uninstall` removes it again and keeps the settings.

## Use

Just play a video. VSR switches on when the video is shown larger than it is, and
off when it is not.

| Key | |
|---|---|
| `Ctrl+u` | turn VSR on or off |
| `Alt+m` | menu with off, all of NVIDIA's modes, and saving as default (mpv 0.38 or newer) |
| `Alt+u` | quality: auto → low → medium → high → ultra |
| `Ctrl+Alt+u` | upscaling mode: standard → highbitrate → streaming → bicubic |
| `Alt+U` (`Alt+Shift+u`) | strength of the current mode: 0 → 25 → 50 → 75 → 100% |
| `Alt+d` | denoise before upscaling: off → low → medium → high → ultra |
| `Alt+b` | deblur before upscaling: off → low → medium → high → ultra |

The modes are NVIDIA's, and mpv shows their names:

- *standard* (`VSR_Low` to `VSR_Ultra`; the default, at *high*) cleans up compression
  artifacts, but hardly sharpens and adds fine grain that flickers.
- *highbitrate* (`HighBitrate_Low` to `_Ultra`) is for clean sources such as Blu-ray and
  stays closest to the original.
- *streaming* (`Streaming_Medium` and `_Ultra`) sharpens outlines and removes blocking.
  Higher strengths can draw hard, unnatural lines on faces, and the default strength is 0%,
  which is a plain upscale. It needs an RTX 30 series or newer; on other cards *standard* is
  used instead.
- *bicubic* is plain upscaling without AI, to compare with.

Denoise and deblur are extra passes that work with every mode, denoise first. Denoise also
smooths away some real texture, and deblur makes noise and artifacts stronger.

Each mode remembers its own strength. Changes last until mpv is closed, unless you pick
*Save current settings as default* in the menu, which writes them to `vsr.conf`. *Reset to
default* goes back to the original settings. Quality *auto* measures the GPU and picks the best level that keeps up with
the frame rate. Keys, defaults and more are in [`vsr.conf`](mpv/vsr.conf).

## Is it better than mpv's own scaler?

Clearly at 3x, slightly at 2x, and hardly at 1.5x or less. The test: 16 frames from 8
scenes of a 1080p web release were scaled down, compressed with x264, and enlarged to
1080p again by mpv. The scores are VMAF-NEG against the original frames; higher is closer
to the original.

| | 3x (360p, 500 kbit/s) | 2x (540p, 1 Mbit/s) | 1.5x (720p, 2 Mbit/s) |
|---|---|---|---|
| **mpv only** (`ewa_lanczossharp`) | 74.3 | 88.9 | 95.4 |
| `VSR_Low` | 78.9 | 90.4 | 95.7 |
| `VSR_High` (default) | 79.4 | 90.9 | 96.0 |
| `VSR_Ultra` | 79.3 | 91.0 | 96.0 |
| `HighBitrate_Ultra` | 79.1 | 90.6 | 96.1 |
| `Streaming_Ultra`, strength 25% | 76.6 | 88.9 | 94.5 |
| `Streaming_Ultra`, strength 100% | 60.5 | 69.8 | 75.6 |
| `Denoise_Medium` + `VSR_High` | 73.0 | 88.7 | 94.8 |
| `Deblur_Medium` + `VSR_High` | 68.0 | 78.2 | 85.0 |

- The level from low to ultra makes little difference.
- Streaming at full strength and deblur look sharper, but end up further from the original.
- PSNR and SSIM slightly prefer mpv's scaler at 2x and 1.5x, and are split at 3x.
- It is one clean source, judged on still frames, so flicker is not covered.

To use VSR only where it helps most, set `min_scale=2` in `vsr.conf`.

## Performance

RTX 3070, throughput of the whole filter including transfers, in *streaming* mode:

| | ultra with denoise medium | ultra | medium with denoise medium |
|---|---|---|---|
| 848x480 → 2544x1440 | 194 fps | 238 fps | 335 fps |
| 1280x720 → 2560x1440 | 109 fps | 134 fps | 221 fps |
| 1920x1080 → 2560x1440 | 51 fps | 66 fps | 110 fps |
| 1920x1080 → 3840x2160 | 46 fps | 57 fps | 98 fps |

*standard* is faster: 93 fps for 1920x1080 → 2560x1440 at ultra.

mpv uses about 0.6 to 1 GB more video memory than without VSR.

## Limitations

- HDR video is left alone, as the model is made for SDR. `hdr=yes` overrides this.
- VSR stays off while the `video-crop` option is set. Cropping stored in the file works.
- *Exact* seeks (`seek ... exact`) are slow far from a keyframe, since mpv sends all
  frames in between through the filter. Normal seeking is not affected.
- `window-scale` is relative to the upscaled size while VSR is on.
- While a file plays, `auto-window-resize` is off once VSR has been used, or mpv would
  resize the window to the upscaled video.
- Filters are no longer saved by mpv's `save-position-on-quit`, as they would be
  restored for the wrong window size.

## How it works

`mpv/vsr.lua` works out the size at which the video is displayed and inserts
`mpv/vsr.vpy` with it. The plugin (`src/`) uploads each frame, converts it to 10-bit
RGB in a CUDA kernel, runs the VFX SDK's `VideoSuperRes` effect (once more each for denoise and deblur), and converts the
result back to the matrix, range and chroma siting of the source.

Loading the model takes about 350 ms. This happens in the background while plain
bicubic frames are shown, and the model is then kept for the life of the mpv process,
because mpv recreates its filters on every seek.

`make ptx` regenerates the kernels (needs `clang`), and `tests/check.py` verifies an
installation.

## License

The code in this repository is under the [MIT License](LICENSE).

NVIDIA's libraries are proprietary and not part of this repository. `install.sh`
gets them from NVIDIA, and using them means accepting the
[NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/).
