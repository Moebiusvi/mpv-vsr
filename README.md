<img src="assets/icon.svg" width="64" height="64" alt="">

# mpv-VSR

NVIDIA RTX Video Super Resolution for mpv on Linux. It upscales whatever you
play to the exact size of the mpv window, in real time, on the GPU.

It works with an unmodified mpv: a small native VapourSynth plugin runs NVIDIA's
VSR model, and an mpv script puts it in the video chain when it is useful.
Python packages, the CUDA toolkit and an NGC account are not needed.

![Big Buck Bunny at 480p, upscaled to 1080p by mpv and by RTX VSR, shown in turn](assets/bunny.png)

The 480p release of *Big Buck Bunny* in a 1080p mpv window, by mpv's best scaler and
by VSR (`VSR_High`), shown in turn. These are two crops of the 1080p picture, enlarged
2× with no smoothing and stored without loss, so the detail survives on a web page.
Look at the eyes, the eyebrows and the fur on the tail.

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

This builds the plugin and downloads NVIDIA's libraries (423 MB, of which 180 MB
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
| `Alt+h` | RTX Video HDR on or off (see below) |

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

For anime, *streaming* at a high strength usually looks best: flat areas stay clean
and lines get crisp. *standard* and *highbitrate* turn the grain and dithering of
anime releases into a fine texture that changes from frame to frame (about twice as
much frame-to-frame change as mpv's scaler in a 1080p → 2160p test).

Denoise and deblur are extra passes that work with every mode, denoise first. Denoise also
smooths away some real texture, and deblur makes noise and artifacts stronger.

Each mode remembers its own strength. Changes last until mpv is closed, unless you pick
*Save current settings as default* in the menu, which writes them to `vsr.conf`. *Reset to
default* goes back to the original settings. Quality *auto* measures the GPU and picks the best level that keeps up with
the frame rate. Keys, defaults and more are in [`vsr.conf`](mpv/vsr.conf).

## RTX Video HDR

NVIDIA's other video model turns SDR video into HDR10: highlights get brighter
while midtones and shadows stay about where they were. Turn it on with `Alt+h`, in
the menu, or with `sdr_to_hdr=yes` in `vsr.conf`, and set `hdr_peak` to the peak
brightness of your display in nits (400 to 2000, default 650). It runs after the
upscaler, and also on its own when the video is not enlarged. It costs little: on
an RTX 3070, 1920x1080 → 3840x2160 drops from 62 to 54 fps, and at 1920x1080 alone it
runs at about 500 fps.

You only see the difference with HDR turned on for the display, for example in
KDE Plasma under *System Settings → Display & Monitor → High Dynamic Range*, or in
GNOME under *Settings → Displays → HDR*. mpv's default `vo=gpu-next` then shows the
result as HDR; if it does not, add `target-colorspace-hint=yes` to `mpv.conf`. With
the display in SDR mode, mpv converts the result back to SDR, and the OSD says so.

It only applies to SDR video. `hdr_contrast`, `hdr_saturation` and
`hdr_middle_gray` in `vsr.conf` adjust NVIDIA's mapping. Installations from before
it was added need `./install.sh` again for its libraries.

## Is it better than mpv's own scaler?

A little at 3x, barely at 2x, and not visibly at 1.5x or less. Plain bicubic scaling is
only slightly worse than mpv's scaler, so VSR is not far ahead of it either.

The test: frames from *Tears of Steel*, taken from the lossless 1920x800 release, were
scaled down, compressed with x264, and enlarged to full size again in mpv. Then the
result is compared with the original frame.

- **Original** is the full-size frame itself, nothing was done to it. It is the goal,
  so it always looks best: detail lost in the small copy cannot be fully recovered.
- **Bicubic** is NVIDIA's own bicubic mode (`VSR_Bicubic`), as simple scaling.
- **mpv only** is mpv's best scaler, from `profile=high-quality` (`ewa_lanczossharp`).
- **VSR_High** and **Streaming_Ultra** are NVIDIA's AI models.

Enlarged 3x (640x266 at 500 kbit/s to 1920x800), crops shown at 200%:

![Crops enlarged 3x: original, bicubic, mpv only, VSR_High and Streaming_Ultra](assets/compare-3x.png)

<details>
<summary>The same crops enlarged 1.5x (1280x534 at 2 Mbit/s)</summary>

![Crops enlarged 1.5x: original, bicubic, mpv only, VSR_High and Streaming_Ultra](assets/compare-1.5x.png)

</details>

For the scores, 16 frames from 8 scenes were tested the same way. They are VMAF-NEG
against the original frames; higher is closer to the original.

| | 3x (500 kbit/s) | 2x (1 Mbit/s) | 1.5x (2 Mbit/s) |
|---|---|---|---|
| **mpv only** (`ewa_lanczossharp`) | 79.0 | 92.0 | 97.1 |
| `VSR_Low` | 81.8 | 92.8 | 97.2 |
| `VSR_High` (default) | 81.6 | 93.0 | 97.3 |
| `VSR_Ultra` | 81.4 | 92.9 | 97.2 |
| `HighBitrate_Ultra` | 82.1 | 93.1 | 97.5 |
| `Streaming_Ultra`, strength 25% | 79.0 | 90.5 | 95.4 |
| `Streaming_Ultra`, strength 100% | 53.8 | 62.7 | 70.8 |
| `Denoise_Medium` + `VSR_High` | 74.5 | 90.4 | 96.0 |
| `Deblur_Medium` + `VSR_High` | 65.6 | 75.9 | 83.1 |

- On the four crops above at 3x, bicubic scored 62.5, mpv only 63.6 and `VSR_High` 66.6.
  At 1.5x all three were within 0.3 of each other.
- The level from low to ultra makes little difference.
- Streaming at full strength and deblur look sharper, but end up further from the original.
- A 1080p web release of a TV series gave the same picture: `VSR_High` against mpv only was
  79.4 to 74.3 at 3x, 90.9 to 88.9 at 2x, and 96.0 to 95.4 at 1.5x.
- PSNR and SSIM see no gain, or slightly prefer mpv's scaler, at 2x and 1.5x.
- Only still frames were compared, so flicker is not covered.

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

- HDR video is not upscaled, as the model is made for SDR. `hdr=yes` overrides this.
- VSR stays off while the `video-crop` option is set. Cropping stored in the file works.
- *Exact* seeks (`seek ... exact`) are slow far from a keyframe, since mpv sends all
  frames in between through the filter. Normal seeking is not affected.
- `window-scale` is relative to the upscaled size while VSR is on.
- While a file plays, `auto-window-resize` is off once VSR has been used, or mpv would
  resize the window to the upscaled video.
- Filters are no longer saved by mpv's `save-position-on-quit`, as they would be
  restored for the wrong window size.

## How it works

`mpv/vsr.lua` works out the exact pixel size at which the video is displayed and
inserts `mpv/vsr.vpy` with it, so that mpv shows the result 1:1 without scaling it
again. The plugin (`src/`) uploads each frame, converts it to 10-bit RGB in a CUDA
kernel, runs the VFX SDK's `VideoSuperRes` effect (once more each for denoise and
deblur), and converts the result to 10-bit 4:4:4 YUV in the matrix and range of the
source. With RTX Video HDR, the upscaled picture goes through the `TrueHDR` effect
first and comes out as BT.2020 YUV with the PQ curve. That model takes its input as
BT.709, so video with other primaries is converted to BT.709 on the way in. mpv takes the colour tags of a
VapourSynth filter's output from its input, so a `format` filter after it tags the
picture as HDR10. Full-resolution chroma keeps the colour detail of the upscaled picture and
allows odd sizes.

Loading the model takes about 350 ms. This happens in the background while plain
bicubic frames are shown, and the model is then kept for the life of the mpv process,
because mpv recreates its filters on every seek.

`make ptx` regenerates the kernels (needs `clang`), and `tests/check.py` verifies an
installation.

## License

The code in this repository is under the [MIT License](LICENSE).

The comparison pictures are processed frames from *Tears of Steel*, (CC) Blender
Foundation | [mango.blender.org](https://mango.blender.org), and *Big Buck Bunny*,
(c) copyright 2008, Blender Foundation | [www.bigbuckbunny.org](https://www.bigbuckbunny.org),
both under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

NVIDIA's libraries are proprietary and not part of this repository. `install.sh`
gets them from NVIDIA, and using them means accepting the
[NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/).
