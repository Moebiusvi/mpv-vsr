// NVIDIA VFX "VideoSuperRes" engine: YUV planes in, upscaled YUV planes out.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Passes that run before the upscaler, in this order.
enum { PRE_DENOISE, PRE_DEBLUR, NUM_PRE };

#define ENGINE_SLOTS 3  // frames that may be in flight at once

// RTX Video HDR (NVIDIA's TrueHDR): SDR in, HDR10 out (PQ, BT.2020 primaries,
// limited range BT.2020 YUV). Values as NVIDIA defines them.
typedef struct {
    int peak;                   // display peak in nits, 400..2000; 0 = off
    int contrast, saturation;   // 0..200, 100 = neutral
    int middle_gray;            // 10..100
} EngineHdr;

typedef struct {
    int device;
    int in_w, in_h, out_w, out_h;
    int ssw, ssh;               // log2 chroma subsampling of the input
    int out_ssw, out_ssh;       // and of the output
    int in_bits, out_bits;      // 8..16
    int quality;                // NVIDIA quality level
    float strength;             // 0..1
    int pre[NUM_PRE];           // NVIDIA quality levels of the passes before it, 0 = off
    EngineHdr hdr;              // RTX Video HDR after upscaling, if hdr.peak > 0
} EngineConfig;

typedef struct {
    float kr, kb;               // YUV matrix
    bool limited;               // TV range
    float siting_x, siting_y;   // chroma position in luma pixels (0, 0.5 or 1)
    // RTX Video HDR takes its input as BT.709. For other primaries, this converts
    // linear RGB to BT.709. Not used without HDR, where the primaries stay as they are.
    bool gamut;
    float gamut_matrix[9];
} EngineColor;

typedef struct {
    const uint8_t *src[3];
    ptrdiff_t src_stride[3];
    uint8_t *dst[3];
    ptrdiff_t dst_stride[3];
} EngineFrame;

typedef struct Engine Engine;

// Loads CUDA and the NVIDIA libraries from libdir. Safe to call repeatedly.
// The RTX Video HDR libraries are loaded if present; if not, only engines that
// use HDR fail, when they are created.
bool engine_global_init(const char *libdir, char *err, size_t err_size);

// Whether the upscaler runs. NVIDIA's upscaler is not made for 1:1, so it is
// skipped when only HDR is wanted at the same size; quality makes no difference then.
bool engine_upscales(const EngineConfig *cfg);

// Engines and loaded models outlive the filter that used them, as mpv recreates
// its filters on every seek. Only the first call in a process is slow (~350 ms).
// Whether engine_acquire() can do without loading a model.
bool engine_is_warm(const EngineConfig *cfg);
Engine *engine_acquire(const EngineConfig *cfg, char *err, size_t err_size);
void engine_release(Engine *e);

// Thread-safe; up to ENGINE_SLOTS calls make progress concurrently.
bool engine_process(Engine *e, const EngineColor *color, const EngineFrame *frame,
                    char *err, size_t err_size);

// GPU time per frame in milliseconds, or a negative value on failure.
double engine_benchmark(Engine *e);
