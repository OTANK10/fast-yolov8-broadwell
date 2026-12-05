/*
 * conv2x6.cpp -- ONE microkernel for every convolution in YOLOv8n (Om, final version).
 *
 *   conv_2x6(d, in, w, bias, out)      3x3 stride 1, 3x3 stride 2 and 1x1, any C, K, H, W
 *
 * Microkernel: 2 output-channel blocks x 6 pixels = 96 outputs in 12 YMM accumulators,
 * plus 2 weight registers and 1 broadcast register = 15 of 16. The inner step (one filter tap
 * = 8 input channels) is inline asm with the registers fixed, because GCC's intrinsics version
 * of the 2x6 tile (conv3x3_s1_v4) carries 11 register copies per tap at 15 live registers.
 * Per tap: 16 weight loads, 48 broadcasts, 96 FMAs, 0 copies, 0 spills.
 *
 * The three kinds of layer differ only in the pixel stride and the taps, so they share it:
 *   3x3 stride 1   9 taps, next pixel 8 floats away  (32 bytes)
 *   3x3 stride 2   9 taps, next pixel 16 floats away (64 bytes)
 *   1x1            1 tap,  next pixel 8 floats away  (32 bytes)
 * Bias is the accumulators' starting value; SiLU (include/epilogue.h) is applied to the 12
 * accumulators before the store, so every conv layer is one pass over its output: no separate
 * bias or SiLU kernel and no packing/scatter for the 1x1 layers.
 *
 * Layouts are the team contract (include/common.h): NCHW8c with halo, weights packed
 * [K/8][C/8][R][S][8 ic][8 oc]. C that is not a multiple of 8 (the stem, C = 3) works because
 * the layout pads channels with zeros (the padded FMAs are wasted, 5 of 8 for the stem).
 *
 * Row remainders: each row is split exactly into 2x6 tiles and 2x5 tiles (same asm, 5 pixels,
 * 10 accumulators): 20 = 4x5, 40 = 5x6 + 2x5, 80 = 10x6 + 4x5, ... No pixel is computed twice.
 * Odd K/8 and very short rows use an intrinsics fallback.
 *
 * Threads: OpenMP over (image, output-channel pair, output row), static schedule. No thread
 * reads another's partial sums (each output is reduced by one thread), so the only
 * synchronization is the implicit barrier at the end of the layer.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <immintrin.h>
#include "common.h"
#include "epilogue.h"
#include "kernels.h"
#include "ukr2x6_asm.inc"

namespace fastyolo {
namespace {

#define UKR2X6(NAME, TAP, KS)                                                                                     \
static __attribute__((noinline)) void NAME(int Cb, int R, int S, const float *ip, size_t in_plane,             \
                                           size_t in_row, const float *w, size_t w_kb, const float *b,         \
                                           float *o, size_t o_kb, int fuse_silu) {                              \
    const __m256 b0 = _mm256_load_ps(b), b1 = _mm256_load_ps(b + CB);                                           \
    __m256 a00 = b0, a01 = b0, a02 = b0, a03 = b0, a04 = b0, a05 = b0;                                         \
    __m256 a10 = b1, a11 = b1, a12 = b1, a13 = b1, a14 = b1, a15 = b1;                                         \
    const long Sb = (long)(w_kb * sizeof(float)); /* bytes from block kb to kb+1 */                              \
    for (int cb = 0; cb < Cb; cb++) {                                                                           \
        const float *icb = ip + (size_t)cb * in_plane;                                                          \
        const float *wcb = w + (size_t)cb * KS * KS * CB * CB; /* KS: taps fixed at compile time */             \
        for (int r = 0; r < KS; r++)                                                                            \
            for (int s = 0; s < KS; s++) {                                                                      \
                const float *row = icb + (size_t)r * in_row + (size_t)s * CB;                                   \
                const float *wt = wcb + (size_t)(r * KS + s) * CB * CB;                                         \
                __asm__ volatile(TAP                                                                            \
                    : [a00] "+x"(a00), [a01] "+x"(a01), [a02] "+x"(a02), [a03] "+x"(a03), [a04] "+x"(a04),      \
                      [a05] "+x"(a05), [a10] "+x"(a10), [a11] "+x"(a11), [a12] "+x"(a12), [a13] "+x"(a13),      \
                      [a14] "+x"(a14), [a15] "+x"(a15)                                                          \
                    : [row] "r"(row), [w] "r"(wt), [S] "r"(Sb)                                                  \
                    : "xmm13", "xmm14", "xmm15", "memory");                                                     \
            }                                                                                                   \
    }                                                                                                           \
    _mm256_store_ps(o + 0 * CB, epilogue_ps(a00, fuse_silu));                                                   \
    _mm256_store_ps(o + 1 * CB, epilogue_ps(a01, fuse_silu));                                                   \
    _mm256_store_ps(o + 2 * CB, epilogue_ps(a02, fuse_silu));                                                   \
    _mm256_store_ps(o + 3 * CB, epilogue_ps(a03, fuse_silu));                                                   \
    _mm256_store_ps(o + 4 * CB, epilogue_ps(a04, fuse_silu));                                                   \
    _mm256_store_ps(o + 5 * CB, epilogue_ps(a05, fuse_silu));                                                   \
    _mm256_store_ps(o + o_kb + 0 * CB, epilogue_ps(a10, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 1 * CB, epilogue_ps(a11, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 2 * CB, epilogue_ps(a12, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 3 * CB, epilogue_ps(a13, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 4 * CB, epilogue_ps(a14, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 5 * CB, epilogue_ps(a15, fuse_silu));                                            \
}

UKR2X6(ukr2x6_ps32_k3, UKR2X6_TAP_PS32, 3) /* 3x3 stride 1 */
UKR2X6(ukr2x6_ps64_k3, UKR2X6_TAP_PS64, 3) /* 3x3 stride 2 */
UKR2X6(ukr2x6_ps32_k1, UKR2X6_TAP_PS32, 1) /* 1x1 */

/* 2x5 (10 accumulators) for row remainders: rows are split into 6s and 5s exactly, as in v10 */
#define UKR2X5(NAME, TAP, KS)                                                                                     \
static __attribute__((noinline)) void NAME(int Cb, int R, int S, const float *ip, size_t in_plane,             \
                                           size_t in_row, const float *w, size_t w_kb, const float *b,         \
                                           float *o, size_t o_kb, int fuse_silu) {                              \
    const __m256 b0 = _mm256_load_ps(b), b1 = _mm256_load_ps(b + CB);                                           \
    __m256 a00 = b0, a01 = b0, a02 = b0, a03 = b0, a04 = b0;                                                   \
    __m256 a10 = b1, a11 = b1, a12 = b1, a13 = b1, a14 = b1;                                                   \
    const long Sb = (long)(w_kb * sizeof(float));                                                               \
    for (int cb = 0; cb < Cb; cb++) {                                                                           \
        const float *icb = ip + (size_t)cb * in_plane;                                                          \
        const float *wcb = w + (size_t)cb * KS * KS * CB * CB; /* KS: taps fixed at compile time */             \
        for (int r = 0; r < KS; r++)                                                                            \
            for (int s = 0; s < KS; s++) {                                                                      \
                const float *row = icb + (size_t)r * in_row + (size_t)s * CB;                                   \
                const float *wt = wcb + (size_t)(r * KS + s) * CB * CB;                                         \
                __asm__ volatile(TAP                                                                            \
                    : [a00] "+x"(a00), [a01] "+x"(a01), [a02] "+x"(a02), [a03] "+x"(a03), [a04] "+x"(a04),      \
                      [a10] "+x"(a10), [a11] "+x"(a11), [a12] "+x"(a12), [a13] "+x"(a13), [a14] "+x"(a14)       \
                    : [row] "r"(row), [w] "r"(wt), [S] "r"(Sb)                                                  \
                    : "xmm13", "xmm14", "xmm15", "memory");                                                     \
            }                                                                                                   \
    }                                                                                                           \
    _mm256_store_ps(o + 0 * CB, epilogue_ps(a00, fuse_silu));                                                   \
    _mm256_store_ps(o + 1 * CB, epilogue_ps(a01, fuse_silu));                                                   \
    _mm256_store_ps(o + 2 * CB, epilogue_ps(a02, fuse_silu));                                                   \
    _mm256_store_ps(o + 3 * CB, epilogue_ps(a03, fuse_silu));                                                   \
    _mm256_store_ps(o + 4 * CB, epilogue_ps(a04, fuse_silu));                                                   \
    _mm256_store_ps(o + o_kb + 0 * CB, epilogue_ps(a10, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 1 * CB, epilogue_ps(a11, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 2 * CB, epilogue_ps(a12, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 3 * CB, epilogue_ps(a13, fuse_silu));                                            \
    _mm256_store_ps(o + o_kb + 4 * CB, epilogue_ps(a14, fuse_silu));                                            \
}

UKR2X5(ukr2x5_ps32_k3, UKR2X5_TAP_PS32, 3)
UKR2X5(ukr2x5_ps64_k3, UKR2X5_TAP_PS64, 3)
UKR2X5(ukr2x5_ps32_k1, UKR2X5_TAP_PS32, 1)

typedef void (*ukr_t)(int, int, int, const float *, size_t, size_t, const float *, size_t, const float *, float *, size_t, int);

/* Fallback for odd K/8 and rows shorter than 6: nk (1 or 2) blocks x np (1..6) pixels, intrinsics. */
static void tile_generic(int nk, int np, int Cb, int R, int S, int pix, const float *ip, size_t in_plane,
                         size_t in_row, const float *w, size_t w_kb, const float *b, float *o, size_t o_kb,
                         int fuse_silu) {
    __m256 acc[2][6];
    for (int k = 0; k < nk; k++)
        for (int j = 0; j < np; j++) acc[k][j] = _mm256_load_ps(b + k * CB);
    for (int cb = 0; cb < Cb; cb++)
        for (int r = 0; r < R; r++)
            for (int s = 0; s < S; s++) {
                const float *row = ip + (size_t)cb * in_plane + (size_t)r * in_row + (size_t)s * CB;
                const float *wt = w + ((size_t)cb * R * S + r * S + s) * CB * CB;
                for (int ci = 0; ci < CB; ci++)
                    for (int k = 0; k < nk; k++) {
                        const __m256 wv = _mm256_load_ps(wt + k * w_kb + ci * CB);
                        for (int j = 0; j < np; j++)
                            acc[k][j] = _mm256_fmadd_ps(_mm256_broadcast_ss(row + (size_t)j * pix + ci), wv, acc[k][j]);
                    }
            }
    for (int k = 0; k < nk; k++)
        for (int j = 0; j < np; j++) _mm256_store_ps(o + k * o_kb + j * CB, epilogue_ps(acc[k][j], fuse_silu));
}

} // namespace

void conv_2x6(const conv_desc_t *d, const float *in, const float *w, const float *bias, float *out) {
    const int Cb = ceil_div(d->C, CB), Kb = ceil_div(d->K, CB), R = d->R, S = d->S, st = d->stride;
    const int hi = d->in_halo, ho = d->out_halo;
    const int Hp = d->H + 2 * hi, Wp = d->W + 2 * hi, OHp = d->OH + 2 * ho, OWp = d->OW + 2 * ho;
    const size_t in_plane = (size_t)Hp * Wp * CB, in_row = (size_t)Wp * CB;
    const size_t o_plane = (size_t)OHp * OWp * CB, o_row = (size_t)OWp * CB;
    const size_t w_kb = (size_t)Cb * R * S * CB * CB;
    const size_t pix = (size_t)st * CB; /* floats between neighbouring output pixels' inputs */
    const int OH = d->OH, OW = d->OW, KP = ceil_div(Kb, 2), N = d->N;
    /* split every row into a 6-pixel and n5 5-pixel tiles: 6a + 5*n5 = OW with n5 = (-OW) mod 6
     * (20 = 4x5, 40 = 5x6 + 2x5, 80 = 10x6 + 4x5, 160 = 25x6 + 2x5, 320 = 50x6 + 4x5). Rows too short
     * for that (OW < 5 * n5, or OW < 5) use the intrinsics fallback. */
    const int n5 = (6 - OW % 6) % 6, full = OW >= 5 && OW >= 5 * n5 && (R == 3 || (R == 1 && st == 1)) && R == S;
    const ukr_t u6 = R == 1 ? ukr2x6_ps32_k1 : st == 1 ? ukr2x6_ps32_k3 : ukr2x6_ps64_k3;
    const ukr_t u5 = R == 1 ? ukr2x5_ps32_k1 : st == 1 ? ukr2x5_ps32_k3 : ukr2x5_ps64_k3;

#pragma omp parallel for collapse(3) schedule(static)
    for (int n = 0; n < N; n++)
        for (int kp = 0; kp < KP; kp++)
            for (int oh = 0; oh < OH; oh++) {
                const int kb = 2 * kp, nk = std::min(2, Kb - kb);
                const float *irow = in + (size_t)n * Cb * in_plane + (size_t)(oh * st + hi - d->pad) * in_row +
                                    (size_t)(hi - d->pad) * CB;
                const float *wk = w + (size_t)kb * w_kb;
                const float *bk = bias + (size_t)kb * CB;
                float *orow = out + ((size_t)n * Kb + kb) * o_plane + (size_t)(oh + ho) * o_row + (size_t)ho * CB;
                if (nk == 2 && full) {
                    int ow = 0;
                    for (; ow < OW - 5 * n5; ow += 6) /* 2x6 tiles */
                        u6(Cb, R, S, irow + (size_t)ow * pix, in_plane, in_row, wk, w_kb, bk, orow + (size_t)ow * CB, o_plane, d->fuse_silu);
                    for (; ow < OW; ow += 5)          /* then exactly n5 2x5 tiles */
                        u5(Cb, R, S, irow + (size_t)ow * pix, in_plane, in_row, wk, w_kb, bk, orow + (size_t)ow * CB, o_plane, d->fuse_silu);
                } else {
                    for (int ow = 0; ow < OW; ow += 6)
                        tile_generic(nk, std::min(6, OW - ow), Cb, R, S, (int)pix, irow + (size_t)ow * pix, in_plane,
                                     in_row, wk, w_kb, bk, orow + (size_t)ow * CB, o_plane, d->fuse_silu);
                }
            }
}


/* ---------------------------------------------------------------------------------------------
 * conv_2x6_grid: the same microkernels, but each layer's output plane is split over the threads as
 * a 2D spatial grid of PR row blocks x PC column blocks (default for 20 threads: 4 x 5), and every
 * thread computes ALL output channels of its block. conv_2x6 instead splits (channel pair, row):
 * full-width row strips per group of 16 channels. Experiment for the report: strips vs grid.
 *
 * Grid shape: env FASTYOLO_GRID="RxC" (R*C must equal the thread count), else the most square
 * factorisation with R <= C (20 -> 4x5, 16 -> 4x4, 12 -> 3x4, 10 -> 2x5, 6 -> 2x3, 2 -> 1x2).
 * A block's width is covered with 2x6 / 2x5 tiles when it splits exactly into them (w = 6a + 5b),
 * otherwise (narrow blocks, e.g. 20 / 5 = 4 columns) with the intrinsics fallback.
 * --------------------------------------------------------------------------------------------- */
static void grid_shape(int T, int *pr, int *pc) {
    if (const char *e = getenv("FASTYOLO_GRID")) {
        int r = 0, c = 0;
        if (sscanf(e, "%dx%d", &r, &c) == 2 && r > 0 && c > 0 && r * c == T) { *pr = r; *pc = c; return; }
    }
    int r = (int)std::sqrt((double)T);
    while (T % r) r--;
    *pr = r; *pc = T / r;
}

void conv_2x6_grid(const conv_desc_t *d, const float *in, const float *w, const float *bias, float *out) {
    const int Cb = ceil_div(d->C, CB), Kb = ceil_div(d->K, CB), R = d->R, S = d->S, st = d->stride;
    const int hi = d->in_halo, ho = d->out_halo;
    const int Hp = d->H + 2 * hi, Wp = d->W + 2 * hi, OHp = d->OH + 2 * ho, OWp = d->OW + 2 * ho;
    const size_t in_plane = (size_t)Hp * Wp * CB, in_row = (size_t)Wp * CB;
    const size_t o_plane = (size_t)OHp * OWp * CB, o_row = (size_t)OWp * CB;
    const size_t w_kb = (size_t)Cb * R * S * CB * CB;
    const size_t pix = (size_t)st * CB;
    const int OH = d->OH, OW = d->OW, N = d->N;
    const bool kind_ok = (R == 3 || (R == 1 && st == 1)) && R == S;
    const ukr_t u6 = R == 1 ? ukr2x6_ps32_k1 : st == 1 ? ukr2x6_ps32_k3 : ukr2x6_ps64_k3;
    const ukr_t u5 = R == 1 ? ukr2x5_ps32_k1 : st == 1 ? ukr2x5_ps32_k3 : ukr2x5_ps64_k3;

#pragma omp parallel
    {
        int T = 1, t = 0;
#ifdef _OPENMP
        T = omp_get_num_threads(); t = omp_get_thread_num();
#endif
        int PR, PC;
        grid_shape(T, &PR, &PC);
        const int br = t / PC, bc = t % PC;                     /* this thread's block */
        const int r0 = (int)((long)OH * br / PR), r1 = (int)((long)OH * (br + 1) / PR);
        const int c0 = (int)((long)OW * bc / PC), c1 = (int)((long)OW * (bc + 1) / PC);
        const int wd = c1 - c0, n5 = (6 - wd % 6) % 6;
        const bool full = kind_ok && wd >= 5 && wd >= 5 * n5;  /* block width splits into 6s and 5s */
        for (int n = 0; n < N; n++)
            for (int kb = 0; kb < Kb; kb += 2) {
                const int nk = std::min(2, Kb - kb);
                const float *wk = w + (size_t)kb * w_kb;
                const float *bk = bias + (size_t)kb * CB;
                for (int oh = r0; oh < r1; oh++) {
                    const float *irow = in + (size_t)n * Cb * in_plane + (size_t)(oh * st + hi - d->pad) * in_row +
                                        (size_t)(hi - d->pad) * CB + (size_t)c0 * pix;
                    float *orow = out + ((size_t)n * Kb + kb) * o_plane + (size_t)(oh + ho) * o_row + (size_t)(ho + c0) * CB;
                    if (nk == 2 && full) {
                        int ow = 0;
                        for (; ow < wd - 5 * n5; ow += 6)
                            u6(Cb, R, S, irow + (size_t)ow * pix, in_plane, in_row, wk, w_kb, bk, orow + (size_t)ow * CB, o_plane, d->fuse_silu);
                        for (; ow < wd; ow += 5)
                            u5(Cb, R, S, irow + (size_t)ow * pix, in_plane, in_row, wk, w_kb, bk, orow + (size_t)ow * CB, o_plane, d->fuse_silu);
                    } else {
                        for (int ow = 0; ow < wd; ow += 6)
                            tile_generic(nk, std::min(6, wd - ow), Cb, R, S, (int)pix, irow + (size_t)ow * pix, in_plane,
                                         in_row, wk, w_kb, bk, orow + (size_t)ow * CB, o_plane, d->fuse_silu);
                    }
                }
            }
    }
}

} // namespace fastyolo
