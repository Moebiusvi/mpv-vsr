// YUV <-> RGB10A2 conversion kernels.
//
// Plain C compiled to PTX by clang, so no CUDA toolkit is needed (see Makefile).

#include "kernels.h"

#define KERNEL __attribute__((device_kernel)) void
#define GID_X (__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x())
#define GID_Y (__nvvm_read_ptx_sreg_ctaid_y() * __nvvm_read_ptx_sreg_ntid_y() + __nvvm_read_ptx_sreg_tid_y())
#define GLOBAL __attribute__((address_space(1)))

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }

static inline float load(const KernelParams *p, int plane, int x, int y)
{
    unsigned long long row = p->plane[plane] + (unsigned long long)y * p->pitch[plane];
    return p->wide ? ((const GLOBAL unsigned short *)row)[x]
                   : ((const GLOBAL unsigned char *)row)[x];
}

static inline void store(const KernelParams *p, int plane, int x, int y, float v)
{
    unsigned long long row = p->plane[plane] + (unsigned long long)y * p->pitch[plane];
    int i = (int)(clampf(v, 0, p->maxval) + 0.5f);
    if (p->wide)
        ((GLOBAL unsigned short *)row)[x] = i;
    else
        ((GLOBAL unsigned char *)row)[x] = i;
}

// x^y for x >= 0, accurate enough for 10-bit values.
static inline float powf_pos(float x, float y)
{
    return x > 0 ? __nvvm_ex2_approx_f(y * __nvvm_lg2_approx_f(x)) : 0;
}

// Converts gamma-encoded RGB to other primaries, in linear light. SDR video is
// taken as gamma 2.4 (BT.1886 with a black display). Colours outside the new
// primaries are clipped.
static inline void convert_gamut(const KernelParams *p, float c[3])
{
    float lin[3];
    for (int k = 0; k < 3; k++)
        lin[k] = powf_pos(clampf(c[k], 0, 1), 2.4f);
    for (int k = 0; k < 3; k++) {
        const float *m = p->gamut_matrix + 3 * k;
        c[k] = powf_pos(clampf(m[0] * lin[0] + m[1] * lin[1] + m[2] * lin[2], 0, 1), 1 / 2.4f);
    }
}

static inline void catmull_rom(float t, float w[4])
{
    float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t3 + 2 * t2 - t);
    w[1] = 0.5f * (3 * t3 - 5 * t2 + 2);
    w[2] = 0.5f * (-3 * t3 + 4 * t2 + t);
    w[3] = 0.5f * (t3 - t2);
}

// Chroma at luma position (x, y): bicubic, with the source's chroma siting.
static inline void chroma_at(const KernelParams *p, int x, int y, float out[2])
{
    float fx = p->ssw ? (x - p->siting_x) / (1 << p->ssw) : x;
    float fy = p->ssh ? (y - p->siting_y) / (1 << p->ssh) : y;
    float bx = __builtin_floorf(fx), by = __builtin_floorf(fy);
    float wx[4], wy[4];
    catmull_rom(fx - bx, wx);
    catmull_rom(fy - by, wy);
    for (int c = 0; c < 2; c++) {
        float sum = 0;
        for (int j = 0; j < 4; j++) {
            int sy = clampi((int)by + j - 1, 0, p->ch - 1);
            for (int i = 0; i < 4; i++)
                sum += wx[i] * wy[j] * load(p, 1 + c, clampi((int)bx + i - 1, 0, p->cw - 1), sy);
        }
        out[c] = (sum - p->c_off) * p->c_scale;
    }
}

KERNEL yuv_to_rgb(KernelParams p)
{
    int x = GID_X, y = GID_Y;
    if (x >= p.w || y >= p.h)
        return;

    float c[2];
    chroma_at(&p, x, y, c);
    float luma = (load(&p, 0, x, y) - p.y_off) * p.y_scale;
    float r = luma + 2 * (1 - p.kr) * c[1];
    float b = luma + 2 * (1 - p.kb) * c[0];
    float g = (luma - p.kr * r - p.kb * b) / (1 - p.kr - p.kb);
    float rgb[3] = {r, g, b};
    if (p.gamut)
        convert_gamut(&p, rgb);

    unsigned ri = (unsigned)(clampf(rgb[0], 0, 1) * 1023 + 0.5f);
    unsigned gi = (unsigned)(clampf(rgb[1], 0, 1) * 1023 + 0.5f);
    unsigned bi = (unsigned)(clampf(rgb[2], 0, 1) * 1023 + 0.5f);
    ((GLOBAL unsigned *)(p.rgb + (unsigned long long)y * p.rgb_pitch))[x] =
        ri | gi << 10 | bi << 20 | 3u << 30;
}

static inline void load_rgb(const KernelParams *p, int x, int y, float rgb[3])
{
    x = clampi(x, 0, p->w - 1);
    y = clampi(y, 0, p->h - 1);
    unsigned v = ((const GLOBAL unsigned *)(p->rgb + (unsigned long long)y * p->rgb_pitch))[x];
    rgb[0] = (v & 1023) / 1023.0f;
    rgb[1] = (v >> 10 & 1023) / 1023.0f;
    rgb[2] = (v >> 20 & 1023) / 1023.0f;
}

static inline float luma_of(const KernelParams *p, const float c[3])
{
    return p->kr * c[0] + (1 - p->kr - p->kb) * c[1] + p->kb * c[2];
}

KERNEL rgb_to_luma(KernelParams p)
{
    int x = GID_X, y = GID_Y;
    if (x >= p.w || y >= p.h)
        return;
    float c[3];
    load_rgb(&p, x, y, c);
    store(&p, 0, x, y, luma_of(&p, c) / p.y_scale + p.y_off);
}

// Weight of a luma-grid sample at distance d from the chroma sample (tent).
static inline float tent(float d) { return clampf(1 - __builtin_fabsf(d) / 2, 0, 1); }

KERNEL rgb_to_chroma(KernelParams p)
{
    int x = GID_X, y = GID_Y;
    if (x >= p.cw || y >= p.ch)
        return;

    int x0 = x << p.ssw, y0 = y << p.ssh;
    float acc[3] = {0, 0, 0}, total = 0;
    for (int j = p.ssh ? -1 : 0; j <= (p.ssh ? 2 : 0); j++) {
        float wy = p.ssh ? tent(j - p.siting_y) : 1;
        for (int i = p.ssw ? -1 : 0; i <= (p.ssw ? 2 : 0); i++) {
            float w = wy * (p.ssw ? tent(i - p.siting_x) : 1);
            float c[3];
            load_rgb(&p, x0 + i, y0 + j, c);
            for (int k = 0; k < 3; k++)
                acc[k] += w * c[k];
            total += w;
        }
    }
    for (int k = 0; k < 3; k++)
        acc[k] /= total;

    float luma = luma_of(&p, acc);
    store(&p, 1, x, y, (acc[2] - luma) / (2 * (1 - p.kb)) / p.c_scale + p.c_off);
    store(&p, 2, x, y, (acc[0] - luma) / (2 * (1 - p.kr)) / p.c_scale + p.c_off);
}

// Packed RGB10A2 to the RGBA8 that RTX Video HDR takes as input. The `rgb` and
// `plane[0]` fields give source and destination, both of size w x h.
KERNEL rgb10_to_rgba8(KernelParams p)
{
    int x = GID_X, y = GID_Y;
    if (x >= p.w || y >= p.h)
        return;
    float c[3];
    load_rgb(&p, x, y, c);
    unsigned v = 255u << 24;
    for (int k = 0; k < 3; k++)
        v |= (unsigned)(c[k] * 255 + 0.5f) << (8 * k);
    ((GLOBAL unsigned *)(p.plane[0] + (unsigned long long)y * p.pitch[0]))[x] = v;
}
