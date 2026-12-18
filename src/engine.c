#define _GNU_SOURCE
#include "engine.h"

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "kernels.h"

// ---------------------------------------------------------------------------
// CUDA driver API and NVIDIA VFX SDK, declared here so that neither the CUDA
// toolkit nor the SDK is needed to build. Both are loaded at run time.

typedef int CUresult, CUdevice, NvCV_Status;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext, *CUstream, *CUevent, *CUmodule, *CUfunction, *NvVFX_Handle;

typedef struct {
    size_t srcXInBytes, srcY;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D;

enum { CU_MEMORYTYPE_HOST = 1, CU_MEMORYTYPE_DEVICE = 2 };
enum { CU_CTX_SCHED_BLOCKING_SYNC = 4, CU_EVENT_BLOCKING_SYNC = 1, CU_EVENT_DISABLE_TIMING = 2 };

typedef struct {
    unsigned width, height;
    int pitch;
    int pixelFormat, componentType;
    unsigned char pixelBytes, componentBytes, numComponents;
    unsigned char planar, gpuMem, colorspace, reserved[2];
    void *pixels;
    void *deletePtr;
    void (*deleteProc)(void *p);
    unsigned long long bufferBytes;
} NvCVImage;

enum { NVCV_RGBA = 6, NVCV_RGB10A2 = 13, NVCV_U8 = 1, NVCV_P32 = 11, NVCV_INTERLEAVED = 0,
       NVCV_GPU = 1 };
enum { VFX_ENCODING_RGB10A2 = 1 };

#define CUDA_FUNCS(X) \
    X(cuInit, "cuInit", (unsigned)) \
    X(cuGetErrorName, "cuGetErrorName", (CUresult, const char **)) \
    X(cuDeviceGet, "cuDeviceGet", (CUdevice *, int)) \
    X(cuDevicePrimaryCtxSetFlags, "cuDevicePrimaryCtxSetFlags_v2", (CUdevice, unsigned)) \
    X(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain", (CUcontext *, CUdevice)) \
    X(cuCtxPushCurrent, "cuCtxPushCurrent_v2", (CUcontext)) \
    X(cuCtxPopCurrent, "cuCtxPopCurrent_v2", (CUcontext *)) \
    X(cuModuleLoadData, "cuModuleLoadData", (CUmodule *, const void *)) \
    X(cuModuleGetFunction, "cuModuleGetFunction", (CUfunction *, CUmodule, const char *)) \
    X(cuLaunchKernel, "cuLaunchKernel", (CUfunction, unsigned, unsigned, unsigned, \
        unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **)) \
    X(cuMemAllocPitch, "cuMemAllocPitch_v2", (CUdeviceptr *, size_t *, size_t, size_t, unsigned)) \
    X(cuMemFree, "cuMemFree_v2", (CUdeviceptr)) \
    X(cuMemAllocHost, "cuMemAllocHost_v2", (void **, size_t)) \
    X(cuMemFreeHost, "cuMemFreeHost", (void *)) \
    X(cuMemcpy2DAsync, "cuMemcpy2DAsync_v2", (const CUDA_MEMCPY2D *, CUstream)) \
    X(cuStreamCreate, "cuStreamCreate", (CUstream *, unsigned)) \
    X(cuStreamDestroy, "cuStreamDestroy_v2", (CUstream)) \
    X(cuStreamSynchronize, "cuStreamSynchronize", (CUstream)) \
    X(cuEventCreate, "cuEventCreate", (CUevent *, unsigned)) \
    X(cuEventDestroy, "cuEventDestroy_v2", (CUevent)) \
    X(cuEventRecord, "cuEventRecord", (CUevent, CUstream)) \
    X(cuEventSynchronize, "cuEventSynchronize", (CUevent))

#define VFX_FUNCS(X) \
    X(NvVFX_CreateEffect, "NvVFX_CreateEffect", (const char *, NvVFX_Handle *)) \
    X(NvVFX_DestroyEffect, "NvVFX_DestroyEffect", (NvVFX_Handle)) \
    X(NvVFX_SetU32, "NvVFX_SetU32", (NvVFX_Handle, const char *, unsigned)) \
    X(NvVFX_SetF32, "NvVFX_SetF32", (NvVFX_Handle, const char *, float)) \
    X(NvVFX_SetImage, "NvVFX_SetImage", (NvVFX_Handle, const char *, NvCVImage *)) \
    X(NvVFX_SetCudaStream, "NvVFX_SetCudaStream", (NvVFX_Handle, const char *, CUstream)) \
    X(NvVFX_Load, "NvVFX_Load", (NvVFX_Handle)) \
    X(NvVFX_Run, "NvVFX_Run", (NvVFX_Handle, int))

#define IMAGE_FUNCS(X) \
    X(NvCVImage_Alloc, "NvCVImage_Alloc", (NvCVImage *, unsigned, unsigned, int, int, \
        unsigned, unsigned, unsigned))

#define DECLARE(name, sym, args) static int (*name) args;
CUDA_FUNCS(DECLARE)
VFX_FUNCS(DECLARE)
IMAGE_FUNCS(DECLARE)
static void (*NvCVImage_Dealloc)(NvCVImage *);
static const char *(*NvCV_GetErrorStringFromCode)(NvCV_Status);

// Dependency order. They are all loaded by absolute path up front so that the
// dynamic linker resolves their mutual dependencies without LD_LIBRARY_PATH.
static const char *const vfx_libs[] = {
    "libcudart-256e6409.so.12.9.79",
    "libnppc.so.12", "libnppial.so.12", "libnppicc.so.12", "libnppidei.so.12", "libnppig.so.12",
    "libcudnn.so.9",
    "libNVCVImage.so", "libnvngxruntime.so", "libVideoFXLocal.so", "libVideoFX.so",
    "libnvVFXVideoSuperRes.so",
};
#define NUM_VFX_LIBS (sizeof(vfx_libs) / sizeof(vfx_libs[0]))
// RTX Video HDR. Optional, as installations from before it was added lack it.
static const char *const hdr_libs[] = {"libnvidia-ngx-truehdr.so.1.2.3", "libnvVFXTrueHDR.so"};

extern const char kernels_ptx[];
__asm__(".section .rodata\n.global kernels_ptx\n.hidden kernels_ptx\nkernels_ptx:\n"
        ".incbin \"" KERNELS_PTX "\"\n.byte 0\n.previous\n");

// ---------------------------------------------------------------------------

#define MAX_DEVICES 16
#define MAX_IDLE_ENGINES 1

// A loaded NVIDIA model with the stream it runs on. Loading takes about 300 ms,
// but a loaded one can switch size and quality at no cost, so they are reused.
typedef struct Model {
    NvVFX_Handle effect;
    NvVFX_Handle pre[NUM_PRE];  // created when first needed
    NvVFX_Handle hdr;           // likewise
    CUstream stream;
    int device;
    bool loaded, pre_loaded[NUM_PRE], hdr_loaded;
    struct Model *next;
} Model;

typedef struct {
    void *up[3], *down[3];      // page-locked staging planes
    CUevent done;
    bool busy;
} Slot;

struct Engine {
    EngineConfig cfg;
    int refs;
    uint64_t last_used;
    Engine *next;

    CUcontext ctx;
    CUfunction yuv_to_rgb, rgb_to_luma, rgb_to_chroma, rgb10_to_rgba8;
    Model *model;
    // rgb_out is what is converted to YUV. With HDR, the upscaler writes to rgb_sdr
    // instead, which is converted to rgba8 for RTX Video HDR, which writes rgb_out.
    NvCVImage rgb_in, rgb_pre[NUM_PRE], rgb_sdr, rgba8, rgb_out;
    NvCVImage *hdr_src;         // the SDR picture RTX Video HDR gets, or NULL
    bool upscale;               // false if only HDR is wanted, at the same size
    CUdeviceptr in_plane[3], out_plane[3];
    size_t in_pitch[3], out_pitch[3];

    pthread_mutex_t lock;       // guards slots and GPU submission order
    pthread_cond_t slot_free;
    Slot slots[ENGINE_SLOTS];
};

static pthread_mutex_t global_lock = PTHREAD_MUTEX_INITIALIZER;
static bool libs_loaded, hdr_libs_loaded;
static CUcontext contexts[MAX_DEVICES];
static Engine *engines;
static Model *spare_models;
static uint64_t use_counter;

static bool fail(char *err, size_t size, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, size, fmt, ap);
    va_end(ap);
    return false;
}

static const char *cu_error(CUresult r)
{
    const char *name = NULL;
    cuGetErrorName(r, &name);
    return name ? name : "unknown CUDA error";
}

#define CU(call) do { \
        CUresult r_ = (call); \
        if (r_) { fail(err, err_size, "%s: %s", #call, cu_error(r_)); goto error; } \
    } while (0)
#define VFX(call) do { \
        NvCV_Status r_ = (call); \
        if (r_) { fail(err, err_size, "%s: %s (%d)", #call, NvCV_GetErrorStringFromCode(r_), r_); goto error; } \
    } while (0)

static bool load_libs(const char *libdir, char *err, size_t err_size)
{
    void *cuda = dlopen("libcuda.so.1", RTLD_NOW);
    if (!cuda)
        return fail(err, err_size, "NVIDIA driver not found: %s", dlerror());
#define X(name, sym, args) \
    *(void **)&name = dlsym(cuda, sym); \
    if (!name) return fail(err, err_size, "the NVIDIA driver does not provide %s", sym);
    CUDA_FUNCS(X)
#undef X

    void *vfx = NULL, *image = NULL;
    for (size_t i = 0; i < NUM_VFX_LIBS; i++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", libdir, vfx_libs[i]);
        void *lib = dlopen(path, RTLD_NOW);
        if (!lib)
            return fail(err, err_size, "cannot load NVIDIA VFX library: %s", dlerror());
        if (!strcmp(vfx_libs[i], "libVideoFX.so"))
            vfx = lib;
        if (!strcmp(vfx_libs[i], "libNVCVImage.so"))
            image = lib;
    }
    hdr_libs_loaded = true;
    for (size_t i = 0; i < sizeof(hdr_libs) / sizeof(hdr_libs[0]); i++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", libdir, hdr_libs[i]);
        hdr_libs_loaded = hdr_libs_loaded && !access(path, R_OK) && dlopen(path, RTLD_NOW);
    }
#define X(name, sym, args) \
    *(void **)&name = dlsym(vfx, sym); \
    if (!name) return fail(err, err_size, "libVideoFX.so does not provide %s", sym);
    VFX_FUNCS(X)
#undef X
#define X(name, sym, args) \
    *(void **)&name = dlsym(image, sym); \
    if (!name) return fail(err, err_size, "libNVCVImage.so does not provide %s", sym);
    IMAGE_FUNCS(X)
    X(NvCVImage_Dealloc, "NvCVImage_Dealloc",)
    X(NvCV_GetErrorStringFromCode, "NvCV_GetErrorStringFromCode",)
#undef X

    CUresult r = cuInit(0);
    if (r)
        return fail(err, err_size, "cuInit: %s", cu_error(r));
    return true;
}

bool engine_global_init(const char *libdir, char *err, size_t err_size)
{
    pthread_mutex_lock(&global_lock);
    if (!libs_loaded) {
        libs_loaded = load_libs(libdir, err, err_size);
        // The VapourSynth core unloads plugins when mpv resets the filter. Stay
        // mapped, so that cached engines survive.
        Dl_info info;
        if (libs_loaded && dladdr((void *)engine_global_init, &info))
            dlopen(info.dli_fname, RTLD_NOW | RTLD_NODELETE);
    }
    bool ok = libs_loaded;
    pthread_mutex_unlock(&global_lock);
    return ok;
}

// Needs global_lock. The primary context is shared with the CUDA runtime
// library that the VFX SDK uses internally.
static CUcontext get_context(int device, char *err, size_t err_size)
{
    if (device < 0 || device >= MAX_DEVICES) {
        fail(err, err_size, "invalid CUDA device %d", device);
        return NULL;
    }
    if (!contexts[device]) {
        CUdevice dev;
        CU(cuDeviceGet(&dev, device));
        cuDevicePrimaryCtxSetFlags(dev, CU_CTX_SCHED_BLOCKING_SYNC);
        CU(cuDevicePrimaryCtxRetain(&contexts[device], dev));
    }
    return contexts[device];
error:
    return NULL;
}

static void plane_size(const EngineConfig *c, bool out, int plane, size_t *bytes, size_t *rows)
{
    int w = out ? c->out_w : c->in_w, h = out ? c->out_h : c->in_h;
    int ssw = out ? c->out_ssw : c->ssw, ssh = out ? c->out_ssh : c->ssh;
    if (plane) {
        w = (w + (1 << ssw) - 1) >> ssw;
        h = (h + (1 << ssh) - 1) >> ssh;
    }
    *bytes = (size_t)w * ((out ? c->out_bits : c->in_bits) > 8 ? 2 : 1);
    *rows = h;
}

// The functions below need global_lock and a current CUDA context.

static void model_free(Model *m)
{
    if (m->effect)
        NvVFX_DestroyEffect(m->effect);
    for (int i = 0; i < NUM_PRE; i++) {
        if (m->pre[i])
            NvVFX_DestroyEffect(m->pre[i]);
    }
    if (m->hdr)
        NvVFX_DestroyEffect(m->hdr);
    if (m->stream)
        cuStreamDestroy(m->stream);
    free(m);
}

static bool effect_create(NvVFX_Handle *effect, CUstream stream, char *err, size_t err_size)
{
    VFX(NvVFX_CreateEffect("VideoSuperRes", effect));
    VFX(NvVFX_SetU32(*effect, "ImageEncodingMode", VFX_ENCODING_RGB10A2));
    VFX(NvVFX_SetCudaStream(*effect, "CudaStream", stream));
    return true;
error:
    return false;
}

static bool effect_setup(NvVFX_Handle effect, int quality, float strength, NvCVImage *src,
                         NvCVImage *dst, bool *loaded, char *err, size_t err_size)
{
    VFX(NvVFX_SetU32(effect, "QualityLevel", quality));
    VFX(NvVFX_SetF32(effect, "Strength", strength));
    VFX(NvVFX_SetImage(effect, "SrcImage0", src));
    VFX(NvVFX_SetImage(effect, "DstImage0", dst));
    if (!*loaded)
        VFX(NvVFX_Load(effect));
    *loaded = true;
    return true;
error:
    return false;
}

static bool hdr_setup(Model *m, const EngineHdr *hdr, NvCVImage *src, NvCVImage *dst,
                      char *err, size_t err_size)
{
    if (!m->hdr) {
        VFX(NvVFX_CreateEffect("TrueHDR", &m->hdr));
        VFX(NvVFX_SetCudaStream(m->hdr, "CudaStream", m->stream));
    }
    VFX(NvVFX_SetU32(m->hdr, "Luminance", hdr->peak));
    VFX(NvVFX_SetU32(m->hdr, "Contrast", hdr->contrast));
    VFX(NvVFX_SetU32(m->hdr, "Saturation", hdr->saturation));
    VFX(NvVFX_SetU32(m->hdr, "MiddleGray", hdr->middle_gray));
    VFX(NvVFX_SetImage(m->hdr, "SrcImage0", src));
    VFX(NvVFX_SetImage(m->hdr, "DstImage0", dst));
    if (!m->hdr_loaded)
        VFX(NvVFX_Load(m->hdr));
    m->hdr_loaded = true;
    return true;
error:
    return false;
}

static Model *model_get(int device, char *err, size_t err_size)
{
    for (Model **it = &spare_models; *it; it = &(*it)->next) {
        Model *m = *it;
        if (m->device == device) {
            *it = m->next;
            return m;
        }
    }
    Model *m = calloc(1, sizeof(*m));
    if (!m) {
        fail(err, err_size, "out of memory");
        return NULL;
    }
    m->device = device;
    CU(cuStreamCreate(&m->stream, 0));
    if (!effect_create(&m->effect, m->stream, err, err_size))
        goto error;
    return m;
error:
    model_free(m);
    return NULL;
}

// Keeps one spare. One that never loaded is not worth keeping.
static void model_put(Model *m)
{
    if (!(m->loaded || m->hdr_loaded) || spare_models) {
        model_free(m);
        return;
    }
    m->next = NULL;
    spare_models = m;
}

static void engine_free(Engine *e)
{
    if (e->model) {
        cuStreamSynchronize(e->model->stream);
        model_put(e->model);
    }
    if (e->rgb_in.pixels)
        NvCVImage_Dealloc(&e->rgb_in);
    for (int i = 0; i < NUM_PRE; i++) {
        if (e->rgb_pre[i].pixels)
            NvCVImage_Dealloc(&e->rgb_pre[i]);
    }
    if (e->rgb_sdr.pixels)
        NvCVImage_Dealloc(&e->rgb_sdr);
    if (e->rgba8.pixels)
        NvCVImage_Dealloc(&e->rgba8);
    if (e->rgb_out.pixels)
        NvCVImage_Dealloc(&e->rgb_out);
    for (int p = 0; p < 3; p++) {
        if (e->in_plane[p])
            cuMemFree(e->in_plane[p]);
        if (e->out_plane[p])
            cuMemFree(e->out_plane[p]);
    }
    for (int s = 0; s < ENGINE_SLOTS; s++) {
        for (int p = 0; p < 3; p++) {
            if (e->slots[s].up[p])
                cuMemFreeHost(e->slots[s].up[p]);
            if (e->slots[s].down[p])
                cuMemFreeHost(e->slots[s].down[p]);
        }
        if (e->slots[s].done)
            cuEventDestroy(e->slots[s].done);
    }
    pthread_cond_destroy(&e->slot_free);
    pthread_mutex_destroy(&e->lock);
    free(e);
}

static CUresult launch(Engine *e, CUfunction fn, KernelParams *p, int w, int h)
{
    enum { BW = 32, BH = 8 };
    void *args[] = { p };
    return cuLaunchKernel(fn, (w + BW - 1) / BW, (h + BH - 1) / BH, 1, BW, BH, 1, 0,
                          e->model->stream, args, NULL);
}

// Queues all passes on the GPU.
static bool run_model(Engine *e, int async, char *err, size_t err_size)
{
    for (int i = 0; i < NUM_PRE; i++) {
        if (e->cfg.pre[i])
            VFX(NvVFX_Run(e->model->pre[i], async));
    }
    if (e->upscale)
        VFX(NvVFX_Run(e->model->effect, async));
    if (e->hdr_src) {
        KernelParams p = {
            .rgb = (CUdeviceptr)e->hdr_src->pixels,
            .rgb_pitch = e->hdr_src->pitch,
            .w = e->rgba8.width,
            .h = e->rgba8.height,
            .plane = {(CUdeviceptr)e->rgba8.pixels},
            .pitch = {e->rgba8.pitch},
        };
        CU(launch(e, e->rgb10_to_rgba8, &p, p.w, p.h));
        VFX(NvVFX_Run(e->model->hdr, async));
    }
    return true;
error:
    return false;
}

static Engine *engine_create(const EngineConfig *cfg, char *err, size_t err_size)
{
    static CUmodule modules[MAX_DEVICES];
    Engine *e = calloc(1, sizeof(*e));
    if (!e) {
        fail(err, err_size, "out of memory");
        return NULL;
    }
    e->cfg = *cfg;
    pthread_mutex_init(&e->lock, NULL);
    pthread_cond_init(&e->slot_free, NULL);

    if (!modules[cfg->device])
        CU(cuModuleLoadData(&modules[cfg->device], kernels_ptx));
    CUmodule module = modules[cfg->device];
    CU(cuModuleGetFunction(&e->yuv_to_rgb, module, "yuv_to_rgb"));
    CU(cuModuleGetFunction(&e->rgb_to_luma, module, "rgb_to_luma"));
    CU(cuModuleGetFunction(&e->rgb_to_chroma, module, "rgb_to_chroma"));
    CU(cuModuleGetFunction(&e->rgb10_to_rgba8, module, "rgb10_to_rgba8"));

    bool hdr = cfg->hdr.peak > 0;
    if (hdr && !hdr_libs_loaded) {
        fail(err, err_size, "the RTX Video HDR libraries are missing; run install.sh again");
        goto error;
    }
    e->upscale = engine_upscales(cfg);

    for (int p = 0; p < 3; p++) {
        size_t bytes, rows;
        plane_size(cfg, false, p, &bytes, &rows);
        CU(cuMemAllocPitch(&e->in_plane[p], &e->in_pitch[p], bytes, rows, 4));
        for (int s = 0; s < ENGINE_SLOTS; s++)
            CU(cuMemAllocHost(&e->slots[s].up[p], bytes * rows));
        plane_size(cfg, true, p, &bytes, &rows);
        CU(cuMemAllocPitch(&e->out_plane[p], &e->out_pitch[p], bytes, rows, 4));
        for (int s = 0; s < ENGINE_SLOTS; s++)
            CU(cuMemAllocHost(&e->slots[s].down[p], bytes * rows));
    }
    for (int s = 0; s < ENGINE_SLOTS; s++)
        CU(cuEventCreate(&e->slots[s].done, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING));

    VFX(NvCVImage_Alloc(&e->rgb_in, cfg->in_w, cfg->in_h, NVCV_RGB10A2, NVCV_P32,
                        NVCV_INTERLEAVED, NVCV_GPU, 32));
    VFX(NvCVImage_Alloc(&e->rgb_out, cfg->out_w, cfg->out_h, NVCV_RGB10A2, NVCV_P32,
                        NVCV_INTERLEAVED, NVCV_GPU, 32));
    if (!(e->model = model_get(cfg->device, err, err_size)))
        goto error;
    Model *m = e->model;
    NvCVImage *src = &e->rgb_in;
    for (int i = 0; i < NUM_PRE; i++) {
        if (!cfg->pre[i])
            continue;
        VFX(NvCVImage_Alloc(&e->rgb_pre[i], cfg->in_w, cfg->in_h, NVCV_RGB10A2, NVCV_P32,
                            NVCV_INTERLEAVED, NVCV_GPU, 32));
        if (!m->pre[i] && !effect_create(&m->pre[i], m->stream, err, err_size))
            goto error;
        if (!effect_setup(m->pre[i], cfg->pre[i], 1, src, &e->rgb_pre[i],
                          &m->pre_loaded[i], err, err_size))
            goto error;
        src = &e->rgb_pre[i];
    }
    if (e->upscale) {
        NvCVImage *dst = &e->rgb_out;
        if (hdr) {
            VFX(NvCVImage_Alloc(&e->rgb_sdr, cfg->out_w, cfg->out_h, NVCV_RGB10A2, NVCV_P32,
                                NVCV_INTERLEAVED, NVCV_GPU, 32));
            dst = &e->rgb_sdr;
        }
        if (!effect_setup(m->effect, cfg->quality, cfg->strength, src, dst,
                          &m->loaded, err, err_size))
            goto error;
        src = dst;
    }
    if (hdr) {
        VFX(NvCVImage_Alloc(&e->rgba8, cfg->out_w, cfg->out_h, NVCV_RGBA, NVCV_U8,
                            NVCV_INTERLEAVED, NVCV_GPU, 32));
        if (!hdr_setup(m, &cfg->hdr, &e->rgba8, &e->rgb_out, err, err_size))
            goto error;
        e->hdr_src = src;
    }
    // The first run at a new size allocates memory. Get it over with now.
    if (!run_model(e, 0, err, err_size))
        goto error;
    CU(cuStreamSynchronize(m->stream));
    return e;

error:
    // A model that failed is in an unknown state; do not reuse it.
    if (e->model)
        e->model->loaded = e->model->hdr_loaded = false;
    engine_free(e);
    return NULL;
}

// Frees unused engines beyond the cache limit. Needs global_lock only.
static void trim_cache(int limit)
{
    while (true) {
        int idle = 0;
        Engine **oldest = NULL;
        for (Engine **it = &engines; *it; it = &(*it)->next) {
            if ((*it)->refs)
                continue;
            idle++;
            if (!oldest || (*it)->last_used < (*oldest)->last_used)
                oldest = it;
        }
        if (idle <= limit)
            return;
        Engine *e = *oldest;
        *oldest = e->next;
        CUcontext old;
        cuCtxPushCurrent(e->ctx);
        engine_free(e);
        cuCtxPopCurrent(&old);
    }
}

static bool same_config(const EngineConfig *a, const EngineConfig *b)
{
    return a->device == b->device && a->in_w == b->in_w && a->in_h == b->in_h &&
           a->out_w == b->out_w && a->out_h == b->out_h && a->ssw == b->ssw &&
           a->ssh == b->ssh && a->out_ssw == b->out_ssw && a->out_ssh == b->out_ssh &&
           a->in_bits == b->in_bits && a->out_bits == b->out_bits &&
           a->quality == b->quality && a->strength == b->strength &&
           !memcmp(a->pre, b->pre, sizeof(a->pre)) && !memcmp(&a->hdr, &b->hdr, sizeof(a->hdr));
}

bool engine_upscales(const EngineConfig *cfg)
{
    return !cfg->hdr.peak || cfg->out_w != cfg->in_w || cfg->out_h != cfg->in_h;
}

static bool model_is_warm(const Model *m, const EngineConfig *cfg)
{
    // A model kept from HDR alone has not loaded the upscaler.
    bool warm = m->device == cfg->device && (!engine_upscales(cfg) || m->loaded);
    for (int i = 0; i < NUM_PRE; i++)
        warm &= !cfg->pre[i] || m->pre_loaded[i];
    return warm && (!cfg->hdr.peak || m->hdr_loaded);
}

bool engine_is_warm(const EngineConfig *cfg)
{
    bool warm = false;
    pthread_mutex_lock(&global_lock);
    for (Model *m = spare_models; m; m = m->next)
        warm |= model_is_warm(m, cfg);
    for (Engine *e = engines; e; e = e->next)
        warm |= !e->refs && model_is_warm(e->model, cfg);
    pthread_mutex_unlock(&global_lock);
    return warm;
}

Engine *engine_acquire(const EngineConfig *cfg, char *err, size_t err_size)
{
    pthread_mutex_lock(&global_lock);
    Engine *e = engines;
    while (e && !same_config(&e->cfg, cfg))
        e = e->next;
    if (!e) {
        // Make room first: engines use several hundred MB of video memory.
        trim_cache(0);
        CUcontext ctx = get_context(cfg->device, err, err_size), old;
        if (ctx) {
            cuCtxPushCurrent(ctx);
            e = engine_create(cfg, err, err_size);
            cuCtxPopCurrent(&old);
        }
        if (e) {
            e->ctx = ctx;
            e->next = engines;
            engines = e;
        }
    }
    if (e) {
        e->refs++;
        e->last_used = ++use_counter;
    }
    pthread_mutex_unlock(&global_lock);
    return e;
}

void engine_release(Engine *e)
{
    if (!e)
        return;
    pthread_mutex_lock(&global_lock);
    e->refs--;
    trim_cache(MAX_IDLE_ENGINES);
    pthread_mutex_unlock(&global_lock);
}

static void copy_plane(uint8_t *dst, ptrdiff_t dst_stride, const uint8_t *src,
                       ptrdiff_t src_stride, size_t bytes, size_t rows)
{
    if (dst_stride == src_stride && (size_t)dst_stride == bytes) {
        memcpy(dst, src, bytes * rows);
        return;
    }
    for (size_t y = 0; y < rows; y++)
        memcpy(dst + y * dst_stride, src + y * src_stride, bytes);
}

static KernelParams kernel_params(const Engine *e, bool out, const EngineColor *color)
{
    const EngineConfig *c = &e->cfg;
    const NvCVImage *rgb = out ? &e->rgb_out : &e->rgb_in;
    int bits = out ? c->out_bits : c->in_bits;
    int ssw = out ? c->out_ssw : c->ssw, ssh = out ? c->out_ssh : c->ssh;
    float max = (1 << bits) - 1, unit = 1 << (bits - 8);
    KernelParams p = {
        .rgb = (CUdeviceptr)rgb->pixels,
        .rgb_pitch = rgb->pitch,
        .w = rgb->width,
        .h = rgb->height,
        .cw = (rgb->width + (1 << ssw) - 1) >> ssw,
        .ch = (rgb->height + (1 << ssh) - 1) >> ssh,
        .ssw = ssw,
        .ssh = ssh,
        .wide = bits > 8,
        .maxval = max,
        .siting_x = color->siting_x,
        .siting_y = color->siting_y,
        .y_off = color->limited ? 16 * unit : 0,
        .y_scale = 1 / (color->limited ? 219 * unit : max),
        .c_off = 128 * unit,
        .c_scale = 1 / (color->limited ? 224 * unit : max),
        .kr = color->kr,
        .kb = color->kb,
    };
    for (int i = 0; i < 3; i++) {
        p.plane[i] = out ? e->out_plane[i] : e->in_plane[i];
        p.pitch[i] = out ? e->out_pitch[i] : e->in_pitch[i];
    }
    if (!out && e->hdr_src && color->gamut) {
        p.gamut = 1;
        memcpy(p.gamut_matrix, color->gamut_matrix, sizeof(p.gamut_matrix));
    }
    return p;
}

// Queues all GPU work for one frame. Needs e->lock and the context.
static bool submit(Engine *e, Slot *slot, const EngineColor *color, char *err, size_t err_size)
{
    for (int p = 0; p < 3; p++) {
        size_t bytes, rows;
        plane_size(&e->cfg, false, p, &bytes, &rows);
        CU(cuMemcpy2DAsync(&(CUDA_MEMCPY2D){
            .srcMemoryType = CU_MEMORYTYPE_HOST, .srcHost = slot->up[p], .srcPitch = bytes,
            .dstMemoryType = CU_MEMORYTYPE_DEVICE, .dstDevice = e->in_plane[p],
            .dstPitch = e->in_pitch[p], .WidthInBytes = bytes, .Height = rows,
        }, e->model->stream));
    }

    // HDR10 is always BT.2020 YUV in limited range.
    EngineColor out_color = *color;
    if (e->hdr_src)
        out_color = (EngineColor){.kr = 0.2627f, .kb = 0.0593f, .limited = true};
    KernelParams in = kernel_params(e, false, color), out = kernel_params(e, true, &out_color);
    CU(launch(e, e->yuv_to_rgb, &in, in.w, in.h));
    if (!run_model(e, 1, err, err_size))
        goto error;
    CU(launch(e, e->rgb_to_luma, &out, out.w, out.h));
    CU(launch(e, e->rgb_to_chroma, &out, out.cw, out.ch));

    for (int p = 0; p < 3; p++) {
        size_t bytes, rows;
        plane_size(&e->cfg, true, p, &bytes, &rows);
        CU(cuMemcpy2DAsync(&(CUDA_MEMCPY2D){
            .srcMemoryType = CU_MEMORYTYPE_DEVICE, .srcDevice = e->out_plane[p],
            .srcPitch = e->out_pitch[p],
            .dstMemoryType = CU_MEMORYTYPE_HOST, .dstHost = slot->down[p], .dstPitch = bytes,
            .WidthInBytes = bytes, .Height = rows,
        }, e->model->stream));
    }
    CU(cuEventRecord(slot->done, e->model->stream));
    return true;
error:
    // Earlier copies may still be using the slot's buffers.
    cuStreamSynchronize(e->model->stream);
    return false;
}

bool engine_process(Engine *e, const EngineColor *color, const EngineFrame *f,
                    char *err, size_t err_size)
{
    CUcontext old;
    Slot *slot = NULL;
    bool ok = false;
    cuCtxPushCurrent(e->ctx);

    pthread_mutex_lock(&e->lock);
    while (!slot) {
        for (int s = 0; s < ENGINE_SLOTS && !slot; s++)
            slot = e->slots[s].busy ? NULL : &e->slots[s];
        if (!slot)
            pthread_cond_wait(&e->slot_free, &e->lock);
    }
    slot->busy = true;
    pthread_mutex_unlock(&e->lock);

    for (int p = 0; p < 3; p++) {
        size_t bytes, rows;
        plane_size(&e->cfg, false, p, &bytes, &rows);
        copy_plane(slot->up[p], bytes, f->src[p], f->src_stride[p], bytes, rows);
    }

    pthread_mutex_lock(&e->lock);
    ok = submit(e, slot, color, err, err_size);
    pthread_mutex_unlock(&e->lock);
    if (!ok)
        goto error;
    ok = false;
    CU(cuEventSynchronize(slot->done));

    for (int p = 0; p < 3; p++) {
        size_t bytes, rows;
        plane_size(&e->cfg, true, p, &bytes, &rows);
        copy_plane(f->dst[p], f->dst_stride[p], slot->down[p], bytes, bytes, rows);
    }
    ok = true;

error:
    pthread_mutex_lock(&e->lock);
    slot->busy = false;
    pthread_cond_signal(&e->slot_free);
    pthread_mutex_unlock(&e->lock);
    cuCtxPopCurrent(&old);
    return ok;
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

double engine_benchmark(Engine *e)
{
    CUcontext old;
    double best = -1;
    cuCtxPushCurrent(e->ctx);
    pthread_mutex_lock(&e->lock);
    // An idle GPU needs a moment to raise its clocks, so take the best of several.
    for (int i = 0; i < 12; i++) {
        double start = now_ms();
        char err[1];
        if (!run_model(e, 0, err, sizeof(err)) || cuStreamSynchronize(e->model->stream)) {
            best = -1;
            break;
        }
        double ms = now_ms() - start;
        if (best < 0 || ms < best)
            best = ms;
    }
    pthread_mutex_unlock(&e->lock);
    cuCtxPopCurrent(&old);
    return best;
}
