# Loaded by mpv's VapourSynth filter; vsr.lua passes the settings as JSON.
import json
import vapoursynth as vs

args = user_data if isinstance(user_data, str) else user_data.decode()
args = json.loads(args)
directory = args.pop("dir")
crop = args.pop("crop", None)
wait = args.pop("wait", False)

if not hasattr(vs.core, "rtxvsr"):
    vs.core.std.LoadPlugin(directory + "/libmpv-vsr.so")

clip = video_in
if crop:
    x, y, w, h = crop
    clip = clip.std.CropAbs(left=x, top=y, width=w, height=h)
if not wait:
    # Shown for the moment it takes to load the model, instead of stalling.
    fmt = clip.format.replace(bits_per_sample=10, subsampling_w=0, subsampling_h=0)
    args["fallback"] = clip.resize.Bicubic(args["width"], args["height"], format=fmt.id)
vs.core.rtxvsr.Upscale(clip, libdir=directory + "/lib", **args).set_output()
