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


def pq_nits(code10):
    """Luminance of a limited-range 10-bit PQ code value."""
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = np.clip((code10 / 4 - 16) / 219, 0, 1) ** (1 / m2)
    return 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)


# RTX Video HDR: SDR in, HDR10 out. Measured on a gradient, as the model treats
# flat pictures differently.
ramp = core.std.BlankClip(format=vs.YUV444P8, width=256, height=64, length=1)


def fill_ramp(n, f):
    f = f.copy()
    np.asarray(f[0])[:] = np.linspace(16, 235, 256).astype(np.uint8)
    for p in (1, 2):
        np.asarray(f[p])[:] = 128
    np.asarray(f[2])[:, :16] = 200       # a red area
    return f


ramp = ramp.std.ModifyFrame(ramp, fill_ramp).std.SetFrameProps(_Matrix=1, _Range=1)
for w, h in ((256, 64), (512, 128)):
    try:
        frame = upscale(ramp, w, h, hdr=1000).get_frame(0)
    except vs.Error as e:
        check(f"RTX Video HDR at {w}x{h} ({e})", False)
        continue
    props = {k: int(frame.props[k]) for k in ("_Matrix", "_Primaries", "_Transfer", "_Range")}
    row = pq_nits(np.asarray(frame[0])[h // 2].astype(float))
    gray, white = row[w // 2], row[w * 254 // 256]
    # Averaged, as the upscaler adds fine grain.
    blocks = row[w // 8:w * 15 // 16].reshape(-1, w // 32).mean(axis=1)
    cr = np.asarray(frame[2])[h // 2, w // 32] / 4
    check(f"RTX Video HDR at {w}x{h} (gray {gray:.0f}, white {white:.0f} nits)",
          props == {"_Matrix": 9, "_Primaries": 9, "_Transfer": 16, "_Range": 0} and
          np.all(np.diff(blocks) > 0) and 25 < gray < 100 and
          250 < white <= 1000 and cr > 140)

plain = upscale(ramp, 512, 128).get_frame(0)
check("no HDR tags without RTX Video HDR", plain.props.get("_Transfer") != 16)
try:
    upscale(ramp, 512, 128, hdr=100)
    check("invalid HDR peak is refused", False)
except vs.Error:
    check("invalid HDR peak is refused", True)


# RTX Video HDR takes its input as BT.709, so other primaries are converted first.
# A BT.709 colour converted to BT.2020 by zimg must come out as the original does,
# and grey must stay grey with the DCI white point.
def linear_patch(rgb, primaries):
    clip = core.std.BlankClip(format=vs.RGBS, width=256, height=64, length=1, color=list(rgb))
    clip = clip.resize.Point(transfer_in_s="linear", transfer_s="linear",
                             primaries_in_s="709", primaries_s=primaries)
    a = np.asarray(clip.get_frame(0)[0])[0, 0], np.asarray(clip.get_frame(0)[1])[0, 0], \
        np.asarray(clip.get_frame(0)[2])[0, 0]
    enc = [float(np.clip(v, 0, 1)) ** (1 / 2.4) for v in a]
    yuv = core.std.BlankClip(format=vs.RGBS, width=256, height=64, length=1, color=enc)
    return yuv.resize.Point(format=vs.YUV444P16, matrix_s="709", range_s="limited")


def hdr_chroma(clip, code):
    clip = clip.std.SetFrameProps(_Matrix=1, _Range=1, _Primaries=code)
    frame = upscale(clip, 256, 64, hdr=1000).get_frame(0)
    return np.array([np.asarray(frame[p])[32, 128] / 4 for p in (1, 2)])


color = (0.45, 0.15, 0.08)
diff = np.abs(hdr_chroma(linear_patch(color, "2020"), 9) -
              hdr_chroma(linear_patch(color, "709"), 1)).max()
off = np.abs(hdr_chroma(linear_patch((0.2, 0.2, 0.2), "709"), 11) - 128).max()
check(f"other primaries converted for RTX Video HDR (off by {diff:.2f}, grey {off:.2f})",
      diff < 1.5 and off < 1)
try:
    upscale(ramp, 512, 128, hdr=1000, primaries=3)
    check("unsupported primaries are refused", False)
except vs.Error:
    check("unsupported primaries are refused", True)

sys.exit(failures > 0)
