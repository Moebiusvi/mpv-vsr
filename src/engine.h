// NVIDIA VFX "VideoSuperRes" engine: YUV planes in, upscaled YUV planes out.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Passes that run before the upscaler, in this order.
enum { PRE_DENOISE, PRE_DEBLUR, NUM_PRE };

#define ENGINE_SLOTS 3  // frames that may be in flight at once

typedef struct {
    int device;
    int in_w, in_h, out_w, out_h;
    int ssw, ssh;               // log2 chroma subsampling of the input
    int out_ssw, out_ssh;       // and of the output
    int in_bits, out_bits;      // 8..16
    int quality;                // NVIDIA quality level
    float strength;             // 0..1
    int pre[NUM_PRE];           // NVIDIA quality levels of the passes before it, 0 = off
} EngineConfig;

typedef struct {
    float kr, kb;               // YUV matrix
    bool limited;               // TV range
    float siting_x, siting_y;   // chroma position in luma pixels (0, 0.5 or 1)
} EngineColor;

typedef struct {
    const uint8_t *src[3];
    ptrdiff_t src_stride[3];
    uint8_t *dst[3];
    ptrdiff_t dst_stride[3];
} EngineFrame;

typedef struct Engine Engine;

// Loads CUDA and the NVIDIA libraries from libdir. Safe to call repeatedly.
bool engine_global_init(const char *libdir, char *err, size_t err_size);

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
