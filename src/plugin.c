// VapourSynth filter: rtxvsr.Upscale(clip, width, height, ...)
#include <math.h>
#include <stddef.h>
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
    bool wait;                  // for the engine instead of showing the fallback
    int primaries;              // of the source (H.273), unless the frames say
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

// Chromaticities (x, y) of red, green, blue and white, by ITU-T H.273 number.
static const struct {
    int code;
    double xy[4][2];
} primaries_table[] = {
    {1, {{0.640, 0.330}, {0.300, 0.600}, {0.150, 0.060}, {0.3127, 0.3290}}},    // BT.709
    {4, {{0.670, 0.330}, {0.210, 0.710}, {0.140, 0.080}, {0.310, 0.316}}},      // BT.470 M
    {5, {{0.640, 0.330}, {0.290, 0.600}, {0.150, 0.060}, {0.3127, 0.3290}}},    // BT.601-625
    {6, {{0.630, 0.340}, {0.310, 0.595}, {0.155, 0.070}, {0.3127, 0.3290}}},    // BT.601-525
    {7, {{0.630, 0.340}, {0.310, 0.595}, {0.155, 0.070}, {0.3127, 0.3290}}},    // SMPTE 240M
    {8, {{0.681, 0.319}, {0.243, 0.692}, {0.145, 0.049}, {0.310, 0.316}}},      // film
    {9, {{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}, {0.3127, 0.3290}}},    // BT.2020
    {11, {{0.680, 0.320}, {0.265, 0.690}, {0.150, 0.060}, {0.314, 0.351}}},     // DCI-P3
    {12, {{0.680, 0.320}, {0.265, 0.690}, {0.150, 0.060}, {0.3127, 0.3290}}},   // Display P3
    {22, {{0.630, 0.340}, {0.295, 0.605}, {0.155, 0.077}, {0.3127, 0.3290}}},   // EBU 3213
};

static void mat_mul(const double a[3][3], const double b[3][3], double out[3][3])
{
    double r[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    memcpy(out, r, sizeof(r));
}

static void mat_invert(const double m[3][3], double out[3][3])
{
    double r[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            // Cofactors, transposed.
            int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
            r[i][j] = m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1];
        }
    }
    double det = m[0][0] * r[0][0] + m[0][1] * r[1][0] + m[0][2] * r[2][0];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            out[i][j] = r[i][j] / det;
}

static void xy_to_xyz(const double xy[2], double out[3])
{
    out[0] = xy[0] / xy[1];
    out[1] = 1;
    out[2] = (1 - xy[0] - xy[1]) / xy[1];
}

// Linear RGB to XYZ, adapted to D65 with the Bradford method if the white differs.
static void rgb_to_xyz_d65(const double xy[4][2], double out[3][3])
{
    double p[3][3], inv[3][3], white[3], d65[3];
    for (int c = 0; c < 3; c++) {
        double v[3];
        xy_to_xyz(xy[c], v);
        for (int k = 0; k < 3; k++)
            p[k][c] = v[k];
    }
    xy_to_xyz(xy[3], white);
    mat_invert(p, inv);
    for (int c = 0; c < 3; c++) {
        double scale = inv[c][0] * white[0] + inv[c][1] * white[1] + inv[c][2] * white[2];
        for (int k = 0; k < 3; k++)
            out[k][c] = p[k][c] * scale;
    }

    xy_to_xyz((const double[2]){0.3127, 0.3290}, d65);
    if (fabs(white[0] - d65[0]) < 1e-6 && fabs(white[2] - d65[2]) < 1e-6)
        return;
    static const double bradford[3][3] = {
        {0.8951, 0.2664, -0.1614}, {-0.7502, 1.7135, 0.0367}, {0.0389, -0.0685, 1.0296},
    };
    double bradford_inv[3][3], adapt[3][3] = {{0}};
    mat_invert(bradford, bradford_inv);
    for (int k = 0; k < 3; k++) {
        double from = 0, to = 0;
        for (int j = 0; j < 3; j++) {
            from += bradford[k][j] * white[j];
            to += bradford[k][j] * d65[j];
        }
        adapt[k][k] = to / from;
    }
    mat_mul(adapt, bradford, adapt);
    mat_mul(bradford_inv, adapt, adapt);
    mat_mul(adapt, out, out);
}

// Sets up the conversion from the given primaries to BT.709, which RTX Video HDR
// takes its input as. 2 = unspecified, taken as BT.709.
static bool gamut_to_709(int code, EngineColor *color, char *err, size_t err_size)
{
    color->gamut = false;
    if (code == 1 || code == 2)
        return true;
    for (size_t i = 0; i < sizeof(primaries_table) / sizeof(primaries_table[0]); i++) {
        if (primaries_table[i].code != code)
            continue;
        double src[3][3], bt709[3][3], m[3][3];
        rgb_to_xyz_d65(primaries_table[i].xy, src);
        rgb_to_xyz_d65(primaries_table[0].xy, bt709);
        mat_invert(bt709, bt709);
        mat_mul(bt709, src, m);
        for (int k = 0; k < 9; k++)
            color->gamut_matrix[k] = m[k / 3][k % 3];
        color->gamut = true;
        return true;
    }
    snprintf(err, err_size, "RTX Video HDR does not support colour primaries %d", code);
    return false;
}

// Reads the frame's colorimetry. mpv sets _ColorSpace/_ColorRange, VapourSynth's
// own names are _Matrix and _Range (_ColorRange before R74). mpv does not pass the
// primaries, so `primaries` gives them, and is -1 when they do not matter.
static bool read_color(const VSMap *props, const VSVideoInfo *vi, const VSAPI *vsapi,
                       int primaries, EngineColor *color, char *err, size_t err_size)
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

    if (primaries < 0) {
        color->gamut = false;
        return true;
    }
    int64_t prop = vsapi->mapGetInt(props, "_Primaries", 0, &e);
    return gamut_to_709(e ? primaries : (int)prop, color, err, err_size);
}

// HDR10. mpv itself ignores these and takes the tags from a format filter.
static void set_hdr_props(VSMap *props, const VSAPI *vsapi)
{
    vsapi->mapSetInt(props, "_Matrix", 9, maReplace);          // BT.2020 NCL
    vsapi->mapSetInt(props, "_ColorSpace", 9, maReplace);
    vsapi->mapSetInt(props, "_Primaries", 9, maReplace);       // BT.2020
    vsapi->mapSetInt(props, "_Transfer", 16, maReplace);       // PQ
    vsapi->mapSetInt(props, "_Range", 0, maReplace);           // limited
    vsapi->mapSetInt(props, "_ColorRange", 1, maReplace);
}

// Automatic quality levels chosen so far. They are kept so that a seek or resize
// neither repeats the measurement nor changes the picture. The output size is
// left out because it has almost no influence on the speed of the upscaler, but
// RTX Video HDR runs at the output size, so with HDR it counts.
static struct {
    int device, in_w, in_h, out_w, out_h;
    const Mode *mode;
    int pre[NUM_PRE];
    bool hdr;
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
            auto_cache[i].hdr == (d->cfg.hdr.peak > 0) &&
            (!auto_cache[i].hdr || (auto_cache[i].out_w == d->cfg.out_w &&
                                    auto_cache[i].out_h == d->cfg.out_h)) &&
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
    auto_cache[i].out_w = d->cfg.out_w;
    auto_cache[i].out_h = d->cfg.out_h;
    auto_cache[i].mode = d->mode;
    memcpy(auto_cache[i].pre, d->cfg.pre, sizeof(d->cfg.pre));
    auto_cache[i].hdr = d->cfg.hdr.peak > 0;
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
        fprintf(f, "ok %dx%d %dx%d %s %s %d\n", d->cfg.in_w, d->cfg.in_h, d->cfg.out_w,
                d->cfg.out_h, d->mode->name, level_names[level], d->cfg.hdr.peak);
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
        d->background = d->fallback && !d->wait && !quick &&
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
        // If the engine failed with HDR, the fallback is shown, which is HDR too: on an
        // error mpv would pass on the input instead, which is SDR but is tagged as HDR.
        bool ready = engine_ready(d);
        VSNode *source = ready && (d->engine || !d->cfg.hdr.peak || !d->fallback) ?
                         d->node : d->fallback;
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
    if (d->cfg.hdr.peak)
        set_hdr_props(vsapi->getFramePropertiesRW(dst), vsapi);

    EngineColor color;
    if (!d->engine)
        snprintf(err + len, sizeof(err) - len, "%s", d->error);
    bool ok = d->engine && read_color(vsapi->getFramePropertiesRO(src),
                                      vsapi->getVideoInfo(d->node), vsapi,
                                      d->cfg.hdr.peak ? d->primaries : -1, &color,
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
        // The output is shown at its exact size, so chroma at full resolution keeps
        // the colour detail of the upscaled picture, and allows odd sizes.
        .out_ssw = 0,
        .out_ssh = 0,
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

    static const struct {
        const char *name;
        int min, max, def;
        size_t offset;
    } hdr_args[] = {
        {"hdr", 400, 2000, 0, offsetof(EngineHdr, peak)},
        {"hdr_contrast", 0, 200, 100, offsetof(EngineHdr, contrast)},
        {"hdr_saturation", 0, 200, 100, offsetof(EngineHdr, saturation)},
        {"hdr_middle_gray", 10, 100, 50, offsetof(EngineHdr, middle_gray)},
    };
    for (size_t i = 0; i < sizeof(hdr_args) / sizeof(hdr_args[0]); i++) {
        int *value = (int *)((char *)&cfg.hdr + hdr_args[i].offset);
        *value = vsapi->mapGetIntSaturated(in, hdr_args[i].name, 0, &e);
        if (e || (i == 0 && !*value)) {
            *value = hdr_args[i].def;
        } else if (*value < hdr_args[i].min || *value > hdr_args[i].max) {
            snprintf(err + len, room, "%s must be between %d and %d%s", hdr_args[i].name,
                     hdr_args[i].min, hdr_args[i].max, i == 0 ? ", or 0 for off" : "");
            goto error;
        }
    }

    d->wait = vsapi->mapGetInt(in, "wait", 0, &e) && !e;
    d->primaries = vsapi->mapGetIntSaturated(in, "primaries", 0, &e);
    if (e)
        d->primaries = 2;
    if (cfg.hdr.peak) {
        EngineColor test;
        if (!gamut_to_709(d->primaries, &test, err + len, room))
            goto error;
    }
    d->fallback = vsapi->mapGetNode(in, "fallback", 0, &e);
    if (d->fallback) {
        const VSVideoInfo *fvi = vsapi->getVideoInfo(d->fallback);
        if (fvi->width != cfg.out_w || fvi->height != cfg.out_h ||
            fvi->format.colorFamily != cfYUV || fvi->format.sampleType != stInteger ||
            fvi->format.bitsPerSample != cfg.out_bits ||
            fvi->format.subSamplingW != cfg.out_ssw || fvi->format.subSamplingH != cfg.out_ssh)
        {
            snprintf(err + len, room, "fallback must have the format and size of the output");
            goto error;
        }
    }

    d->cfg = cfg;
    d->mode = mode;
    // Without upscaling the level makes no difference: nothing to measure, and one
    // engine for all of them.
    d->level = engine_upscales(&cfg) ? level : 3;
    d->fps = vsapi->mapGetFloat(in, "fps", 0, &e);
    d->libdir = strdup(vsapi->mapGetData(in, "libdir", 0, NULL));
    const char *status_file = vsapi->mapGetData(in, "status_file", 0, &e);
    d->status_file = !e && status_file[0] ? strdup(status_file) : NULL;
    pthread_mutex_init(&d->lock, NULL);
    pthread_cond_init(&d->loaded, NULL);

    d->vi = *vi;
    d->vi.width = cfg.out_w;
    d->vi.height = cfg.out_h;
    vsapi->queryVideoFormat(&d->vi.format, cfYUV, stInteger, cfg.out_bits, cfg.out_ssw, cfg.out_ssh, core);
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
                             "hdr:int:opt;hdr_contrast:int:opt;hdr_saturation:int:opt;"
                             "hdr_middle_gray:int:opt;primaries:int:opt;"
                             "status_file:data:opt;fallback:vnode:opt;wait:int:opt;",
                             "clip:vnode;", create, NULL, plugin);
}
