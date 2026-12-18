#!/usr/bin/python3
"""Checks the installed plugin on the GPU. Needs VapourSynth's Python and NumPy.

usage: tests/check.py [PLUGIN_DIR]   (default: ~/.local/share/mpv-vsr)
"""
import hashlib
import os
import sys

import numpy as np
import vapoursynth as vs

data = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
DIR = sys.argv[1] if len(sys.argv) > 1 else data + "/mpv-vsr"
core = vs.core
core.std.LoadPlugin(DIR + "/libmpv-vsr.so")
failures = 0


def upscale(clip, w, h, **args):
    return core.rtxvsr.Upscale(clip, w, h, libdir=DIR + "/lib", **args)


def check(name, ok):
    global failures
    failures += not ok
    print("ok  " if ok else "FAIL", name)


def digest(frame):
    h = hashlib.md5()
    for p in range(3):
        h.update(np.ascontiguousarray(frame[p]).tobytes())
    return h.hexdigest()


def noise_clip(length):
    """Smooth random pictures, different in every frame."""
    blank = core.std.BlankClip(format=vs.YUV420P8, width=40, height=24, length=length)

    def fill(n, f):
        f = f.copy()
        rng = np.random.default_rng(n)
        for p in range(3):
            a = np.asarray(f[p])
            np.copyto(a, rng.integers(60, 200, a.shape, np.uint8))
        return f

    return blank.std.ModifyFrame(blank, fill).resize.Bicubic(640, 384)


# Flat colors must come back unchanged, whatever the format. Strength 0 leaves
# only the conversions; the model itself may shift a color by about 1/255.
worst = 0
for fmt in (vs.YUV420P8, vs.YUV422P8, vs.YUV444P8, vs.YUV420P10, vs.YUV444P10, vs.YUV420P16):
    unit = 1 << (core.get_video_format(fmt).bits_per_sample - 8)
    for matrix in (1, 6, 9):
        for limited in (0, 1):
            for color in ((126, 128, 128), (81, 100, 150), (150, 110, 120), (40, 135, 122)):
                clip = core.std.BlankClip(format=fmt, width=320, height=180, length=1,
                                          color=[c * unit for c in color])
                clip = clip.std.SetFrameProps(_Matrix=matrix, _Range=1 - limited)
                frame = upscale(clip, 640, 360, strength=0).get_frame(0)
                for p in range(3):
                    a = np.asarray(frame[p])
                    worst = max(worst, abs(a[a.shape[0] // 2, a.shape[1] // 2] / 4 - color[p]))
check(f"flat colors (off by {worst:.2f}/255 at most)", worst <= 0.75)

# White only survives if the range is read correctly.
for limited, white in ((1, 235), (0, 255)):
    clip = core.std.BlankClip(format=vs.YUV420P8, width=320, height=180, length=1,
                              color=[white, 128, 128])
    clip = clip.std.SetFrameProps(_Matrix=1, _Range=1 - limited)
    got = np.asarray(upscale(clip, 640, 360, quality="high").get_frame(0)[0])[180, 320] / 4
    check(f"{'limited' if limited else 'full'} range white ({got:.1f}, expected {white})",
          abs(got - white) < 1.5)

clip = noise_clip(40)
ultra = upscale(clip, 1280, 768, quality="ultra")
sequential = [digest(ultra.get_frame(n)) for n in range(40)]
parallel = [digest(f) for f in upscale(clip, 1280, 768, quality="ultra").frames(prefetch=8)]
check("frames stay in order under load", sequential == parallel and len(set(parallel)) == 40)

upscale(clip, 1600, 960, quality="low").get_frame(0)
again = upscale(clip, 1280, 768, quality="ultra")
check("reused model gives the same result", digest(again.get_frame(7)) == sequential[7])

# Switching the extra passes on and off reuses the models in other combinations.
clean = upscale(clip, 1280, 768, mode="streaming", quality="ultra", denoise="medium", deblur="high")
first = digest(clean.get_frame(7))
plain = digest(upscale(clip, 1280, 768, mode="streaming", quality="ultra").get_frame(7))
again = upscale(clip, 1280, 768, mode="streaming", quality="ultra", denoise="medium", deblur="high")
check("denoise and deblur change the picture, repeatably",
      first != plain and digest(again.get_frame(7)) == first)

try:
    upscale(clip, 320, 200)
    check("downscaling is refused", False)
except vs.Error:
    check("downscaling is refused", True)

# The output is shown at its exact size, so odd sizes must work, with full chroma.
odd = upscale(clip, 1281, 769)
frame = odd.get_frame(0)
check("odd output size gives 4:4:4", (frame.width, frame.height) == (1281, 769) and
      odd.format.subsampling_w == 0 and odd.format.subsampling_h == 0 and
      np.asarray(frame[1]).shape == (769, 1281))

sys.exit(failures > 0)
