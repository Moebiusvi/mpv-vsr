# Loaded by mpv's VapourSynth filter; vsr.lua passes the settings as JSON.
import json
import vapoursynth as vs

args = user_data if isinstance(user_data, str) else user_data.decode()
args = json.loads(args)
directory = args.pop("dir")
crop = args.pop("crop", None)
wait = args.pop("wait", False)
source = args.pop("source", None)   # zimg names of the colorimetry, for HDR

if not hasattr(vs.core, "rtxvsr"):
    vs.core.std.LoadPlugin(directory + "/libmpv-vsr.so")

clip = video_in
if crop:
    x, y, w, h = crop
    clip = clip.std.CropAbs(left=x, top=y, width=w, height=h)
if wait:
    args["wait"] = 1
if not wait or args.get("hdr"):
    # Shown for the moment it takes to load the model, instead of stalling, and with
    # HDR also if it fails.
    fmt = clip.format.replace(bits_per_sample=10, subsampling_w=0, subsampling_h=0)
    convert = {}
    if args.get("hdr"):
        # A plain conversion to HDR10, roughly as bright as RTX Video HDR in midtones.
        convert = dict(matrix_in_s=source["matrix"], primaries_in_s=source["primaries"],
                       range_in_s=source["range"], transfer_in_s="470m",
                       matrix_s="2020ncl", primaries_s="2020", range_s="limited",
                       transfer_s="st2084", nominal_luminance=220)
    args["fallback"] = clip.resize.Bicubic(args["width"], args["height"], format=fmt.id,
                                           **convert)
vs.core.rtxvsr.Upscale(clip, libdir=directory + "/lib", **args).set_output()
