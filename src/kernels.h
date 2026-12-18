// Parameter block shared by the host code and the CUDA kernels.
#pragma once

typedef struct {
    unsigned long long plane[3];    // YUV planes (device pointers)
    unsigned long long rgb;         // packed RGB10A2 image
    unsigned pitch[3];              // bytes
    unsigned rgb_pitch;             // bytes
    int w, h;                       // luma / RGB size
    int cw, ch;                     // chroma plane size
    int ssw, ssh;                   // log2 chroma subsampling
    int wide;                       // 1 = 16-bit samples, 0 = 8-bit
    int maxval;                     // highest YUV code value
    float siting_x, siting_y;       // chroma position, in luma pixels
    float y_off, y_scale;           // code value <-> [0, 1] luma
    float c_off, c_scale;           // code value <-> [-0.5, 0.5] chroma
    float kr, kb;                   // luma coefficients of the YUV matrix
    int gamut;                      // 1 = convert the RGB with `gamut_matrix`
    float gamut_matrix[9];          // linear light, row-major
} KernelParams;
