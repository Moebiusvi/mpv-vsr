// VapourSynth filter: rtxvsr.Upscale(clip, width, height, ...)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#include <VapourSynth4.h>

#include "engine.h"

#define MAX_AUTO_CACHE 8
#define GPU_BUDGET 0.6          // share of the frame time inference may take in auto mode

typedef struct {
    const char *name;
    int levels[4];              // low, medium, high, ultra
} Mode;

// NVIDIA's quality level numbers. Streaming only exists as medium and ultra.
static const Mode modes[] = {
    {"standard", {1, 2, 3, 4}},
    {"highbitrate", {16, 17, 18, 19}},
    {"streaming", {21, 21, 23, 23}},
    {"bicubic", {0, 0, 0, 0}},
};
static const struct {
    const char *name;
    int first_level;            // NVIDIA's number for low
} pre_passes[NUM_PRE] = {[PRE_DENOISE] = {"denoise", 8}, [PRE_DEBLUR] = {"deblur", 12}};
static const char *const level_names[4] = {"low", "medium", "high", "ultra"};

typedef struct {
    VSNode *node;
    VSNode *fallback;           // optional; shown until the engine is ready
    VSVideoInfo vi;
    EngineConfig cfg;
    const Mode *mode;
    int level;                  // -1 = automatic
    double fps;
    char *libdir, *status_file;

    // The engine is set up by the first frame request, not during creation,
    // which would block mpv's playback loop.
    pthread_mutex_t lock;
    pthread_cond_t loaded;
    pthread_t loader;
    bool started;               // loading has begun
    bool background;            // loader is in use; show fallback frames meanwhile
    bool done;                  // engine is valid, or NULL if loading failed
    Engine *engine;
    char error[400];
} Filter;

// Reads the frame's colorimetry. mpv sets _ColorSpace/_ColorRange, VapourSynth's
// own names are _Matrix and _Range (_ColorRange before R74).
static bool read_color(const VSMap *props, const VSVideoInfo *vi, const VSAPI *vsapi,
                       EngineColor *color, char *err, size_t err_size)
{
    int e, unset;
    int64_t matrix = vsapi->mapGetInt(props, "_Matrix", 0, &unset);
    if (unset)
        matrix = vsapi->mapGetInt(props, "_ColorSpace", 0, &unset);
    if (unset || matrix == 2)
        matrix = vi->width >= 1280 || vi->height > 576 ? 1 : 6;

    switch (matrix) {
    case 1: color->kr = 0.2126f; color->kb = 0.0722f; break;            // BT.709
    case 4: color->kr = 0.30f; color->kb = 0.11f; break;                // FCC
    case 5:
    case 6: color->kr = 0.299f; color->kb = 0.114f; break;              // BT.601
    case 7: color->kr = 0.212f; color->kb = 0.087f; break;              // SMPTE 240M
    case 9:
    case 10: color->kr = 0.2627f; color->kb = 0.0593f; break;           // BT.2020
    default:
        snprintf(err, err_size, "unsupported YUV matrix %d", (int)matrix);
        return false;
    }

    color->limited = true;
    int64_t range = vsapi->mapGetInt(props, "_Range", 0, &e);
    if (!e) {
        color->limited = range == 0;
    } else {
        range = vsapi->mapGetInt(props, "_ColorRange", 0, &e);
        if (!e)
            color->limited = range == 1;
    }

    // 0=left, 1=center, 2=topleft, 3=top, 4=bottomleft, 5=bottom
    int64_t loc = vsapi->mapGetInt(props, "_ChromaLocation", 0, &e);
    if (e || loc < 0 || loc > 5)
        loc = 0;
    color->siting_x = loc & 1 ? 0.5f : 0;
    color->siting_y = loc < 2 ? 0.5f : loc < 4 ? 0 : 1;
    return true;
}

// Automatic quality levels chosen so far. They are kept so that a seek or resize
// neither repeats the measurement nor changes the picture. The output size is
// left out because it has almost no influence on the speed.
static struct {
    int device, in_w, in_h;
    const Mode *mode;
    int pre[NUM_PRE];
    double fps;
    int level;
} auto_cache[MAX_AUTO_CACHE];
static int auto_cache_pos;
static pthread_mutex_t auto_lock = PTHREAD_MUTEX_INITIALIZER;

static int cached_level(const Filter *d)
{
    int level = -1;
    pthread_mutex_lock(&auto_lock);
    for (int i = 0; i < MAX_AUTO_CACHE; i++) {
        if (auto_cache[i].mode == d->mode && !memcmp(auto_cache[i].pre, d->cfg.pre, sizeof(d->cfg.pre)) &&
            auto_cache[i].fps == d->fps &&
            auto_cache[i].device == d->cfg.device &&
            auto_cache[i].in_w == d->cfg.in_w && auto_cache[i].in_h == d->cfg.in_h)
            level = auto_cache[i].level;
    }
    pthread_mutex_unlock(&auto_lock);
    return level;
}

static void cache_level(const Filter *d, int level)
{
    pthread_mutex_lock(&auto_lock);
    int i = auto_cache_pos;
    auto_cache_pos = (i + 1) % MAX_AUTO_CACHE;
    auto_cache[i].device = d->cfg.device;
    auto_cache[i].in_w = d->cfg.in_w;
    auto_cache[i].in_h = d->cfg.in_h;
    auto_cache[i].mode = d->mode;
    memcpy(auto_cache[i].pre, d->cfg.pre, sizeof(d->cfg.pre));
    auto_cache[i].fps = d->fps;
    auto_cache[i].level = level;
    pthread_mutex_unlock(&auto_lock);
}

// Finds the best level that keeps up with the video.
static Engine *measure_level(Filter *d, int *level)
{
    const int *levels = d->mode->levels;
    double budget = 1000 / (d->fps > 1 ? d->fps : 30) * GPU_BUDGET;
    for (int l = 3; l >= 0; l--) {
        if (l < 3 && levels[l] == levels[l + 1])
            continue;
        bool last = levels[l] == levels[0];
        d->cfg.quality = levels[l];
        Engine *e = engine_acquire(&d->cfg, d->error, sizeof(d->error));
        if (!e)
            continue;           // e.g. out of video memory: a lower level may fit
        double ms = engine_benchmark(e);
        if (ms >= 0 && (ms <= budget || last)) {
            *level = l;
            cache_level(d, l);
            return e;
        }
        engine_release(e);
        if (ms < 0)
            snprintf(d->error, sizeof(d->error), "inference failed");
    }
    return NULL;
}

// Tells the mpv script what was chosen, as it has no other way to find out.
static void write_status(const Filter *d, int level)
{
    if (!d->status_file)
        return;
    FILE *f = fopen(d->status_file, "w");
    if (!f)
        return;
    if (!d->engine) {
        fprintf(f, "error %s\n", d->error);
    } else {
        fprintf(f, "ok %dx%d %dx%d %s %s\n", d->cfg.in_w, d->cfg.in_h, d->cfg.out_w,
                d->cfg.out_h, d->mode->name, level_names[level]);
    }
    fclose(f);
}

static void load_engine(Filter *d)
{
    Engine *e = NULL;
    int level = d->level;
    if (engine_global_init(d->libdir, d->error, sizeof(d->error))) {
        if (level < 0)
            level = cached_level(d);
        if (level < 0) {
            e = measure_level(d, &level);
        } else {
            d->cfg.quality = d->mode->levels[level];
            e = engine_acquire(&d->cfg, d->error, sizeof(d->error));
        }
    }
    pthread_mutex_lock(&d->lock);
    d->engine = e;
    d->done = true;
    pthread_cond_broadcast(&d->loaded);
    pthread_mutex_unlock(&d->lock);
    write_status(d, level);
}

static void *loader_thread(void *arg)
{
    load_engine(arg);
    return NULL;
}

// Loads the engine on the first call. Returns false if a fallback frame is to be
// shown because loading takes a while. After a seek or resize it is quick, and
// waiting is better than a visible change in sharpness.
static bool engine_ready(Filter *d)
{
    pthread_mutex_lock(&d->lock);
    if (!d->started) {
        d->started = true;
        bool quick = engine_is_warm(&d->cfg) && (d->level >= 0 || cached_level(d) >= 0);
        d->background = d->fallback && !quick &&
                        !pthread_create(&d->loader, NULL, loader_thread, d);
        if (!d->background) {
            pthread_mutex_unlock(&d->lock);
            load_engine(d);
            pthread_mutex_lock(&d->lock);
        }
    }
    while (!d->done && !d->background)
        pthread_cond_wait(&d->loaded, &d->lock);
    bool ready = d->done;
    pthread_mutex_unlock(&d->lock);
    return ready;
}

static const VSFrame *VS_CC get_frame(int n, int reason, void *instance, void **frame_data,
                                      VSFrameContext *ctx, VSCore *core, const VSAPI *vsapi)
{
    Filter *d = instance;
    if (reason == arInitial) {
        VSNode *source = engine_ready(d) ? d->node : d->fallback;
        *frame_data = source;
        vsapi->requestFrameFilter(n, source, ctx);
        return NULL;
    }
    if (reason != arAllFramesReady)
        return NULL;
    if (*frame_data != d->node)
        return vsapi->getFrameFilter(n, d->fallback, ctx);

    char err[512] = "RTX VSR: ";
    size_t len = strlen(err);
    const VSFrame *src = vsapi->getFrameFilter(n, d->node, ctx);
    VSFrame *dst = vsapi->newVideoFrame(&d->vi.format, d->vi.width, d->vi.height, src, core);

    EngineColor color;
    if (!d->engine)
        snprintf(err + len, sizeof(err) - len, "%s", d->error);
    bool ok = d->engine && read_color(vsapi->getFramePropertiesRO(src),
                                      vsapi->getVideoInfo(d->node), vsapi, &color,
                                      err + len, sizeof(err) - len);
    if (ok) {
        EngineFrame f;
        for (int p = 0; p < 3; p++) {
            f.src[p] = vsapi->getReadPtr(src, p);
            f.src_stride[p] = vsapi->getStride(src, p);
            f.dst[p] = vsapi->getWritePtr(dst, p);
            f.dst_stride[p] = vsapi->getStride(dst, p);
        }
        ok = engine_process(d->engine, &color, &f, err + len, sizeof(err) - len);
    }
    vsapi->freeFrame(src);
    if (!ok) {
        vsapi->freeFrame(dst);
        vsapi->setFilterError(err, ctx);
        return NULL;
    }
    return dst;
}

static void VS_CC filter_free(void *instance, VSCore *core, const VSAPI *vsapi)
{
    (void)core;
    Filter *d = instance;
    if (d->background)
        pthread_join(d->loader, NULL);
    vsapi->freeNode(d->node);
    vsapi->freeNode(d->fallback);
    engine_release(d->engine);
    pthread_mutex_destroy(&d->lock);
    pthread_cond_destroy(&d->loaded);
    free(d->libdir);
    free(d->status_file);
    free(d);
}

static void VS_CC create(const VSMap *in, VSMap *out, void *user, VSCore *core, const VSAPI *vsapi)
{
    (void)user;
    char err[512] = "RTX VSR: ";
    size_t len = strlen(err), room = sizeof(err) - len;
    int e;

    Filter *d = calloc(1, sizeof(*d));
    d->node = vsapi->mapGetNode(in, "clip", 0, NULL);
    const VSVideoInfo *vi = vsapi->getVideoInfo(d->node);
    const VSVideoFormat *f = &vi->format;

    if (f->colorFamily != cfYUV || f->sampleType != stInteger || f->bitsPerSample > 16 ||
        f->subSamplingW > 1 || f->subSamplingH > 1 || vi->width < 1 || vi->height < 1)
    {
        snprintf(err + len, room, "only constant-format 4:2:0, 4:2:2, 4:4:0 and 4:4:4 "
                 "integer YUV is supported");
        goto error;
    }

    EngineConfig cfg = {
        .device = vsapi->mapGetIntSaturated(in, "device", 0, &e),
        .in_w = vi->width,
        .in_h = vi->height,
        .out_w = vsapi->mapGetIntSaturated(in, "width", 0, NULL),
        .out_h = vsapi->mapGetIntSaturated(in, "height", 0, NULL),
        .ssw = f->subSamplingW,
        .ssh = f->subSamplingH,
        .in_bits = f->bitsPerSample,
        .out_bits = 10,
        .strength = vsapi->mapGetFloatSaturated(in, "strength", 0, &e),
    };
    if (e)
        cfg.strength = 1;
    if (cfg.out_w < cfg.in_w || cfg.out_h < cfg.in_h) {
        snprintf(err + len, room, "cannot downscale (%dx%d to %dx%d)",
                 cfg.in_w, cfg.in_h, cfg.out_w, cfg.out_h);
        goto error;
    }
    if (cfg.out_w % (1 << cfg.ssw) || cfg.out_h % (1 << cfg.ssh)) {
        snprintf(err + len, room, "output size %dx%d does not fit the chroma subsampling",
                 cfg.out_w, cfg.out_h);
        goto error;
    }
    if (!(cfg.strength >= 0 && cfg.strength <= 1)) {
        snprintf(err + len, room, "strength must be between 0 and 1");
        goto error;
    }

    const char *mode_name = vsapi->mapGetData(in, "mode", 0, &e);
    const Mode *mode = e ? &modes[0] : NULL;
    for (size_t i = 0; !mode && i < sizeof(modes) / sizeof(modes[0]); i++) {
        if (!strcmp(mode_name, modes[i].name))
            mode = &modes[i];
    }
    if (!mode) {
        snprintf(err + len, room, "unknown mode '%.40s'", mode_name);
        goto error;
    }

    const char *quality = vsapi->mapGetData(in, "quality", 0, &e);
    bool automatic = e || !strcmp(quality, "auto");
    int level = -1;
    for (int i = 0; !automatic && i < 4; i++) {
        if (!strcmp(quality, level_names[i]))
            level = i;
    }
    if (!automatic && level < 0) {
        snprintf(err + len, room, "unknown quality '%.40s'", quality);
        goto error;
    }

    for (int i = 0; i < NUM_PRE; i++) {
        const char *value = vsapi->mapGetData(in, pre_passes[i].name, 0, &e);
        if (e || !strcmp(value, "off"))
            continue;
        for (int l = 0; l < 4; l++) {
            if (!strcmp(value, level_names[l]))
                cfg.pre[i] = pre_passes[i].first_level + l;
        }
        if (!cfg.pre[i]) {
            snprintf(err + len, room, "unknown %s level '%.40s'", pre_passes[i].name, value);
            goto error;
        }
    }

    d->fallback = vsapi->mapGetNode(in, "fallback", 0, &e);
    if (d->fallback) {
        const VSVideoInfo *fvi = vsapi->getVideoInfo(d->fallback);
        if (fvi->width != cfg.out_w || fvi->height != cfg.out_h ||
            fvi->format.colorFamily != cfYUV || fvi->format.sampleType != stInteger ||
            fvi->format.bitsPerSample != cfg.out_bits ||
            fvi->format.subSamplingW != cfg.ssw || fvi->format.subSamplingH != cfg.ssh)
        {
            snprintf(err + len, room, "fallback must have the format and size of the output");
            goto error;
        }
    }

    d->cfg = cfg;
    d->mode = mode;
    d->level = level;
    d->fps = vsapi->mapGetFloat(in, "fps", 0, &e);
    d->libdir = strdup(vsapi->mapGetData(in, "libdir", 0, NULL));
    const char *status_file = vsapi->mapGetData(in, "status_file", 0, &e);
    d->status_file = !e && status_file[0] ? strdup(status_file) : NULL;
    pthread_mutex_init(&d->lock, NULL);
    pthread_cond_init(&d->loaded, NULL);

    d->vi = *vi;
    d->vi.width = cfg.out_w;
    d->vi.height = cfg.out_h;
    vsapi->queryVideoFormat(&d->vi.format, cfYUV, stInteger, cfg.out_bits, cfg.ssw, cfg.ssh, core);
    VSFilterDependency deps[] = {{d->node, rpStrictSpatial}, {d->fallback, rpStrictSpatial}};
    vsapi->createVideoFilter(out, "Upscale", &d->vi, get_frame, filter_free, fmParallel,
                             deps, d->fallback ? 2 : 1, d, core);
    return;

error:
    vsapi->mapSetError(out, err);
    vsapi->freeNode(d->node);
    vsapi->freeNode(d->fallback);
    free(d);
}

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi)
{
    vspapi->configPlugin("io.github.mpv-vsr", "rtxvsr", "NVIDIA RTX Video Super Resolution",
                         VS_MAKE_VERSION(1, 0), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("Upscale",
                             "clip:vnode;width:int;height:int;libdir:data;mode:data:opt;"
                             "quality:data:opt;strength:float:opt;denoise:data:opt;deblur:data:opt;fps:float:opt;device:int:opt;"
                             "status_file:data:opt;fallback:vnode:opt;",
                             "clip:vnode;", create, NULL, plugin);
}
