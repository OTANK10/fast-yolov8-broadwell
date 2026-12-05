/*
 * yolov8n.cpp -- the whole YOLOv8n graph (batch 1, 640x640, FP32) on the team's kernels.
 *
 *   ./build/yolov8n <weights.bin> <input.bin> <output.bin> [reps] [--kernels 2x6|team] [--threads T] [--images P]
 *     --kernels grid  conv_2x6_grid: same kernels, each layer split over the threads as a 2D spatial grid
 *     --kernels 2x6   (default) every conv is conv_2x6 (src/conv2x6.cpp): one 2x6 inline-asm microkernel,
 *                     bias + SiLU fused, for 3x3 s1, 3x3 s2 and 1x1
 *     --kernels team  the mid-project kernels below (one per owner), bias/SiLU as separate passes
 *     --threads T     strong scaling: one image, every layer split over T OpenMP threads
 *     --images P      weak scaling: P images on P threads, one whole image per thread (no sharing)
 *     --batch N       batch: N images on T (--threads) cores, two ways: image-parallel (each core takes
 *                     whole images from a shared queue) and layer-parallel (images one after another,
 *                     every layer split over T). Also reports the one-time costs (weights, buffers) so the
 *                     cost per image can be shown amortizing as N grows.
 *     weights.bin  from pipeline/export_weights.py (BatchNorm already folded by the ONNX export)
 *     input.bin    1x3x640x640 float32 NCHW (the OpenCV blob: pixels / 255, RGB)
 *     output.bin   1x84x8400 float32, the same tensor OpenCV DNN's forward() returns
 *
 * Kernels (all unchanged, from the team branches):
 *   3x3 stride 1  conv3x3_s1_v2           src/conv3x3_s1.cpp (Om): 2x5 tile, SiLU fused in its epilogue
 *   3x3 stride 2  kernel_v3               omalley-kernel-code/kernel.c (O'Malley): 2x6 tile, conv only
 *   1x1           conv1x1_6x16            kernel-micro-bench/conv11/kernel.c (Simon): 6x16 GEMM tile
 *   SiLU          silu                    kernel-micro-bench/silu/kernel.c (Simon): after 1x1 and 3x3 s2
 *                 (the 3x3 s1 layers get SiLU from Om's fused epilogue, include/epilogue.h)
 *   SPPF pools    sppf_pool_v2            src/sppf.cpp: separable 5x5 max, shared pair maxes
 *   DFL softmax   softmax                 kernel-micro-bench/softmax/kernel.c (Simon)
 * Everything else here is glue: weight loading, the 1x1 packing loop, bias for the stride-2
 * kernel, upsample, concat, residual add, layout conversion and the Detect box decode.
 *
 * Activations are NCHW8c with a 1-pixel zero halo everywhere (include/common.h), so C2f's
 * Split is a pointer offset and its Concat is free: every producer writes its own slice.
 * The four neck Concats (model.11/14/17/20) are plain copies.
 */
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "common.h"
#include "epilogue.h"
#include "kernels.h"
#include "team_kernels.h"

using namespace fastyolo;

/* ------------------------------------------------------------ tensors ---- */
struct Tensor {
    float *p = nullptr;
    int C = 0, H = 0, W = 0;
    size_t plane() const { return (size_t)(H + 2) * (W + 2) * CB; }
    size_t size() const { return (size_t)ceil_div(C, CB) * plane(); }
    Tensor slice(int c0, int c) const { /* channels c0..c0+c */
        assert(c0 % CB == 0);
        return {p + (size_t)(c0 / CB) * plane(), c, H, W};
    }
};

/* every activation buffer is allocated (zeroed) on the first forward pass and reused after */
static Tensor buf(const std::string &name, int C, int H, int W) {
    static thread_local std::map<std::string, Tensor> pool; /* per thread: --images runs P forwards at once */
    Tensor &t = pool[name];
    if (!t.p) t = {alloc_aligned(blk_size(1, C, H, W, 1)), C, H, W};
    assert(t.C == C && t.H == H && t.W == W);
    return t;
}

/* ------------------------------------------------------------ weights ---- */
struct Conv {
    int K, C, R, S, stride, pad, silu;
    float *w;    /* team layout [K/8][C/8][R][S][8 ic][8 oc] (pack_weights) */
    float *bias; /* [K] padded to a multiple of 8 */
    float *b16;  /* 1x1 only: B of conv1x1_6x16, [K/16][C][16] (pairs of output blocks) */
};
static std::map<std::string, Conv> g_conv;

static void load_weights(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    struct { char name[48]; int32_t K, C, R, S, stride, pad, silu; } h;
    while (fread(&h, sizeof h, 1, f) == 1) {
        Conv L = {h.K, h.C, h.R, h.S, h.stride, h.pad, h.silu, nullptr, nullptr, nullptr};
        std::vector<float> w((size_t)L.K * L.C * L.R * L.S);
        L.bias = alloc_aligned(ceil_div(L.K, CB) * CB);
        if (fread(w.data(), 4, w.size(), f) != w.size() || fread(L.bias, 4, L.K, f) != (size_t)L.K) exit(1);
        L.w = alloc_aligned(wpack_size(L.K, L.C, L.R, L.S));
        pack_weights(w.data(), L.K, L.C, L.R, L.S, L.w);
        if (L.R == 1) { /* conv1x1_6x16 computes 16 output channels per call */
            if (L.K % 16 || L.C > 512) { fprintf(stderr, "%s: 1x1 needs K %% 16 == 0 and C <= 512\n", h.name); exit(1); }
            /* interleave output blocks 2j and 2j+1: b16[j][c][0..15] */
            const int Cb = L.C / CB;
            L.b16 = alloc_aligned((size_t)L.K * L.C);
            for (int k = 0; k < L.K; k++)
                for (int c = 0; c < L.C; c++)
                    L.b16[((size_t)(k / 16) * L.C + c) * 16 + k % 16] =
                        L.w[((size_t)(k / CB) * Cb + c / CB) * CB * CB + (c % CB) * CB + k % CB];
        }
        g_conv[std::string(h.name, strnlen(h.name, sizeof h.name))] = L;
    }
    fclose(f);
}

/* ------------------------------------------------------------- timing ---- */
/* Per top-level module (model.0 .. model.22) and per kernel. Cycles = TSC ticks x 3.4/2.4,
 * as the team reports them (ece028: TSC 2.4 GHz, core assumed at its 3.4 GHz turbo). */
enum Kind { S1, S2, S2_BIAS_SILU, C1X1, SPPF, DFL_SOFTMAX, NKIND };
static bool g_team = false; /* --kernels team: the mid-project kernels; default: conv_2x6 everywhere */
static bool g_grid = false; /* --kernels grid: conv_2x6_grid (threads as a 2D spatial grid; experiment) */
static const char *KIND_NAME_TEAM[NKIND] = {
    "3x3 s1   conv3x3_s1_v2 (Om), SiLU fused",
    "3x3 s2   kernel_v3 (O'Malley), conv only",
    "3x3 s2   bias + silu() (glue + Simon)",
    "1x1      conv1x1_6x16 + packing + silu() (Simon)",
    "SPPF     sppf_pool_v2 (3 pools + concat)",
    "DFL      softmax() (Simon)"};
static const char *KIND_NAME_2X6[NKIND] = {
    "3x3 s1   conv_2x6, bias + SiLU fused",
    "3x3 s2   conv_2x6, bias + SiLU fused",
    "(none: bias and SiLU are fused)",
    "1x1      conv_2x6, bias + SiLU fused",
    "SPPF     sppf_pool_v2 (3 pools + concat)",
    "DFL      softmax() (Simon)"};
struct Prof {
    std::vector<std::string> group;
    std::vector<uint64_t> ticks;
    std::vector<double> flops;
    uint64_t kind[NKIND] = {};
    int depth = 0, cur = 0;
};
static thread_local Prof g_prof; /* per thread, for --images */

struct Scope { /* times one top-level module; nested calls (conv inside c2f) only add FLOPs */
    uint64_t t0;
    explicit Scope(const std::string &name) {
        if (g_prof.depth++) return;
        std::string g = name.substr(0, name.find('.', 6)); /* "model.2.m.0.cv1" -> "model.2" */
        auto it = std::find(g_prof.group.begin(), g_prof.group.end(), g);
        g_prof.cur = (int)(it - g_prof.group.begin());
        if (it == g_prof.group.end()) { g_prof.group.push_back(g); g_prof.ticks.push_back(0); g_prof.flops.push_back(0); }
        t0 = rdtsc();
    }
    ~Scope() { if (--g_prof.depth == 0) g_prof.ticks[g_prof.cur] += rdtsc() - t0; }
};
struct Timer {
    Kind k; uint64_t t0;
    explicit Timer(Kind k) : k(k), t0(rdtsc()) {}
    ~Timer() { g_prof.kind[k] += rdtsc() - t0; }
};

/* ------------------------------------------------- kernel call glue ---- */
/* 1x1 conv = GEMM [pixels x C] x [C x K] on Simon's 6x16 micro-kernel. For each run of 6 interior
 * pixels: pack A (6 x C, column-major) once, then for each pair of output blocks start C at the
 * bias, call the kernel, SiLU the 6x16 tile while it is in L1, and scatter it to the 2 NCHW8c planes. */
static void conv1x1(const conv_desc_t &d, const float *in, const Conv &L, float *out) {
    const int HW = d.H * d.W, Wp = d.W + 2;
    const size_t plane = (size_t)(d.H + 2) * Wp * CB; /* same H, W, halo for input and output */
    alignas(32) float A[6 * 512], c[6 * 16], y[6 * 16];
    size_t off[6];
    for (int q0 = 0; q0 < HW; q0 += 6) {
        const int m = std::min(6, HW - q0); /* HW % 6 tail: repeat the last pixel, store only m rows */
        for (int i = 0; i < 6; i++) {
            const int q = q0 + std::min(i, m - 1);
            off[i] = ((size_t)(q / d.W + 1) * Wp + q % d.W + 1) * CB;
        }
        for (int p = 0; p < d.C; p++)
            for (int i = 0; i < 6; i++) A[p * 6 + i] = in[(p / CB) * plane + off[i] + p % CB];
        for (int j = 0; j < d.K / 16; j++) {
            for (int i = 0; i < 6; i++) std::memcpy(c + i * 16, L.bias + j * 16, 16 * sizeof(float));
            conv1x1_6x16(d.C, A, L.b16 + (size_t)j * d.C * 16, c);
            const float *r = c;
            if (d.fuse_silu) { silu(96, c, y); r = y; }
            for (int i = 0; i < m; i++) {
                std::memcpy(out + (2 * j) * plane + off[i], r + i * 16, CB * sizeof(float));
                std::memcpy(out + (2 * j + 1) * plane + off[i], r + i * 16 + CB, CB * sizeof(float));
            }
        }
    }
}

/* O'Malley's kernel returns the bare convolution (its accumulators start at zero, it takes no
 * bias); add the bias and apply SiLU row by row while the row is in L1. */
static void conv3x3_s2(const conv_desc_t &d, const float *in, const Conv &L, float *out) {
    { Timer t(S2); conv3x3_s2_omalley_v3(&d, in, L.w, out); }
    Timer t(S2_BIAS_SILU);
    static thread_local float *tmp = nullptr; /* one output row, sized on the first (warm-up) pass for the widest layer */
    static thread_local int tmp_len = 0;
    if (d.OW * CB > tmp_len) { free(tmp); tmp_len = d.OW * CB; tmp = alloc_aligned(tmp_len); }
    const int OWp = d.OW + 2;
    for (int kb = 0; kb < d.K / CB; kb++) {
        const __m256 b = _mm256_load_ps(L.bias + kb * CB);
        for (int y = 0; y < d.OH; y++) {
            float *row = out + (((size_t)kb * (d.OH + 2) + y + 1) * OWp + 1) * CB;
            for (int i = 0; i < d.OW * CB; i += CB) _mm256_store_ps(tmp + i, _mm256_add_ps(_mm256_load_ps(row + i), b));
            if (d.fuse_silu) silu(d.OW * CB, tmp, row);
            else std::memcpy(row, tmp, d.OW * CB * sizeof(float));
        }
    }
}

/* --------------------------------------------------------- the layers ---- */
/* Conv(+BN folded)+SiLU. `out` is an optional destination view (a C2f slice). */
static Tensor conv(const std::string &name, const Tensor &x, Tensor out = {}) {
    Scope s(name);
    const Conv &L = g_conv.at(name);
    const int OH = (x.H + 2 * L.pad - L.R) / L.stride + 1, OW = (x.W + 2 * L.pad - L.S) / L.stride + 1;
    if (!out.p) out = buf(name, L.K, OH, OW);
    const conv_desc_t d = {1, L.C, x.H, x.W, L.K, L.R, L.S, L.stride, L.pad, OH, OW, 1, 1, L.silu};
    g_prof.flops[g_prof.cur] += 2.0 * L.K * L.C * L.R * L.S * OH * OW;
    if (!g_team) { Timer t(L.R == 1 ? C1X1 : L.stride == 1 ? S1 : S2); (g_grid ? conv_2x6_grid : conv_2x6)(&d, x.p, L.w, L.bias, out.p); }
    else if (L.R == 1) { Timer t(C1X1); conv1x1(d, x.p, L, out.p); }
    else if (L.stride == 1) { Timer t(S1); conv3x3_s1_v2(&d, x.p, L.w, L.bias, out.p); }
    else conv3x3_s2(d, x.p, L, out.p);
    return out;
}

static void add(Tensor y, const Tensor &x) { /* Bottleneck shortcut, y += x (halos are 0 + 0) */
    const long n = (long)y.size();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i += CB) _mm256_store_ps(y.p + i, _mm256_add_ps(_mm256_load_ps(y.p + i), _mm256_load_ps(x.p + i)));
}

/* C2f: cv1 -> split in 2 -> n Bottlenecks (3x3, 3x3, + shortcut) -> concat all -> cv2.
 * The concat buffer holds [cv1 output (both halves), m.0, ..., m.n-1]; each producer writes its slice. */
static Tensor c2f(const std::string &name, const Tensor &x, int n, bool shortcut) {
    Scope s(name);
    const int c = g_conv.at(name + ".cv1").K / 2;
    Tensor y = buf(name + ".cat", (2 + n) * c, x.H, x.W);
    conv(name + ".cv1", x, y.slice(0, 2 * c));
    for (int i = 0; i < n; i++) {
        const std::string m = name + ".m." + std::to_string(i);
        Tensor in = y.slice((1 + i) * c, c);
        Tensor out = conv(m + ".cv2", conv(m + ".cv1", in), y.slice((2 + i) * c, c));
        if (shortcut) add(out, in);
    }
    return conv(name + ".cv2", y);
}

/* SPPF: cv1 -> [x, P(x), P(P(x)), P(P(P(x)))] (5x5 max-pools, written as one concat) -> cv2 */
static Tensor sppf(const std::string &name, const Tensor &x) {
    Scope s(name);
    Tensor a = conv(name + ".cv1", x);
    Tensor y = buf(name + ".cat", 4 * a.C, a.H, a.W);
    { Timer t(SPPF); sppf_pool_v2(1, a.C, a.H, a.W, a.p, 1, y.p, 1); }
    return conv(name + ".cv2", y);
}

static Tensor upsample(const std::string &name, const Tensor &x) { /* nearest, x2 */
    Scope s(name);
    Tensor y = buf(name, x.C, 2 * x.H, 2 * x.W);
#pragma omp parallel for collapse(2) schedule(static)
    for (int cb = 0; cb < x.C / CB; cb++)
        for (int i = 0; i < y.H; i++)
            for (int j = 0; j < y.W; j++)
                std::memcpy(y.p + cb * y.plane() + ((size_t)(i + 1) * (y.W + 2) + j + 1) * CB,
                            x.p + cb * x.plane() + ((size_t)(i / 2 + 1) * (x.W + 2) + j / 2 + 1) * CB,
                            CB * sizeof(float));
    return y;
}

static Tensor concat(const std::string &name, const Tensor &a, const Tensor &b) { /* along channels */
    Scope s(name);
    Tensor y = buf(name, a.C + b.C, a.H, a.W);
    const long na = (long)a.size(), nb = (long)b.size(), chunk = 16384; /* 64 KB pieces, split over threads */
#pragma omp parallel for schedule(static)
    for (long i = 0; i < na + nb; i += chunk) {
        const long e = std::min(i + chunk, na + nb);
        if (i < na) std::memcpy(y.p + i, a.p + i, (std::min(e, na) - i) * sizeof(float));
        if (e > na) std::memcpy(y.p + std::max(i, na), b.p + (std::max(i, na) - na), (e - std::max(i, na)) * sizeof(float));
    }
    return y;
}

/* NCHW8c interior -> rows of a [C][ld] matrix starting at column a0 (anchor index) */
static void to_rows(const Tensor &t, float *dst, int ld, int a0) {
#pragma omp parallel for schedule(static)
    for (int c = 0; c < t.C; c++)
        for (int y = 0; y < t.H; y++)
            for (int x = 0; x < t.W; x++)
                dst[(size_t)c * ld + a0 + y * t.W + x] =
                    t.p[(c / CB) * t.plane() + ((size_t)(y + 1) * (t.W + 2) + x + 1) * CB + c % CB];
}

/* Detect: per level, box branch cv2.i (3x3, 3x3, 1x1 -> 4x16 DFL bins) and class branch cv3.i
 * (3x3, 3x3, 1x1 -> 80 logits); then DFL (softmax over 16 bins, expectation), box decode with the
 * anchor grid and stride, sigmoid on the classes. out = [84][A]: cx, cy, w, h, 80 class scores. */
static void detect(const std::string &name, const Tensor P[3], float *out) {
    Scope s(name);
    const int A = P[0].H * P[0].W + P[1].H * P[1].W + P[2].H * P[2].W; /* 8400 anchors */
    static thread_local float *box = alloc_aligned((size_t)64 * A), *prob = alloc_aligned((size_t)64 * A);
    for (int i = 0, a0 = 0; i < 3; a0 += P[i].H * P[i].W, i++) {
        const std::string cv2 = name + ".cv2." + std::to_string(i), cv3 = name + ".cv3." + std::to_string(i);
        to_rows(conv(cv2 + ".2", conv(cv2 + ".1", conv(cv2 + ".0", P[i]))), box, A, a0);
        to_rows(conv(cv3 + ".2", conv(cv3 + ".1", conv(cv3 + ".0", P[i]))), out + 4 * A, A, a0);
    }
    assert(A % 8 == 0); /* softmax() works on 8 anchors per vector */
    { Timer t(DFL_SOFTMAX); softmax(4, A, box, prob); } /* [4 sides][16 bins][A] */
    const float *pr = prob; /* thread_local: take the pointer before the parallel loop */
    for (int i = 0, a0 = 0; i < 3; a0 += P[i].H * P[i].W, i++) {
        const float stride = 8 << i;
        const int Wi = P[i].W;
#pragma omp parallel for schedule(static)
        for (int y = 0; y < P[i].H; y++)
            for (int x = 0; x < Wi; x++) {
                const int a = a0 + y * Wi + x;
                float dist[4] = {0, 0, 0, 0}; /* left, top, right, bottom in grid cells */
                for (int side = 0; side < 4; side++)
                    for (int b = 0; b < 16; b++) dist[side] += b * pr[(side * 16 + b) * A + a];
                const float x1 = x + 0.5f - dist[0], y1 = y + 0.5f - dist[1];
                const float x2 = x + 0.5f + dist[2], y2 = y + 0.5f + dist[3];
                out[0 * A + a] = (x1 + x2) / 2 * stride;
                out[1 * A + a] = (y1 + y2) / 2 * stride;
                out[2 * A + a] = (x2 - x1) * stride;
                out[3 * A + a] = (y2 - y1) * stride;
            }
    }
#pragma omp parallel for schedule(static)
    for (int i = 4 * A; i < 84 * A; i += 8) { /* sigmoid = 1 / (1 + exp(-x)), exp from include/epilogue.h */
        const __m256 e = exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(out + i)));
        _mm256_storeu_ps(out + i, _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e)));
    }
}

/* ------------------------------------------------------------ YOLOv8n ---- */
static void forward(const float *image, float *out) {
    Tensor x = buf("images", 3, 640, 640);
    { /* NCHW -> NCHW8c (3 channels in one block of 8, 5 stay 0), row-parallel */
        Scope s("input");
#pragma omp parallel for schedule(static)
        for (int y = 0; y < 640; y++)
            for (int xx = 0; xx < 640; xx++)
                for (int c = 0; c < 3; c++)
                    x.p[((size_t)(y + 1) * 642 + xx + 1) * CB + c] = image[((size_t)c * 640 + y) * 640 + xx];
    }

    /* backbone */
    Tensor x0 = conv("model.0", x);                     /* 320x320x16  P1 */
    Tensor x1 = conv("model.1", x0);                    /* 160x160x32  P2 */
    Tensor x2 = c2f("model.2", x1, 1, true);
    Tensor x3 = conv("model.3", x2);                    /*  80x80x64   P3 */
    Tensor x4 = c2f("model.4", x3, 2, true);
    Tensor x5 = conv("model.5", x4);                    /*  40x40x128  P4 */
    Tensor x6 = c2f("model.6", x5, 2, true);
    Tensor x7 = conv("model.7", x6);                    /*  20x20x256  P5 */
    Tensor x8 = c2f("model.8", x7, 1, true);
    Tensor x9 = sppf("model.9", x8);

    /* neck */
    Tensor x10 = upsample("model.10", x9);
    Tensor x11 = concat("model.11", x10, x6);
    Tensor x12 = c2f("model.12", x11, 1, false);
    Tensor x13 = upsample("model.13", x12);
    Tensor x14 = concat("model.14", x13, x4);
    Tensor x15 = c2f("model.15", x14, 1, false);        /* P3 out, 80x80x64  */
    Tensor x16 = conv("model.16", x15);
    Tensor x17 = concat("model.17", x16, x12);
    Tensor x18 = c2f("model.18", x17, 1, false);        /* P4 out, 40x40x128 */
    Tensor x19 = conv("model.19", x18);
    Tensor x20 = concat("model.20", x19, x9);
    Tensor x21 = c2f("model.21", x20, 1, false);        /* P5 out, 20x20x256 */

    /* head */
    const Tensor P[3] = {x15, x18, x21};
    detect("model.22", P, out);
}

/* ---------------------------------------------------------------- main ---- */
static std::vector<float> read_file(const char *path, size_t n) {
    std::vector<float> v(n);
    FILE *f = fopen(path, "rb");
    if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "cannot read %zu floats from %s\n", n, path); exit(1); }
    fclose(f);
    return v;
}

static double tsc_ghz() { /* TSC ticks per ns, measured once (outside timing) */
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    const uint64_t t0 = rdtsc();
    do clock_gettime(CLOCK_MONOTONIC, &b);
    while ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec) < 50e6);
    return (rdtsc() - t0) / ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec));
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    std::vector<const char *> pos;
    int threads = 1, images = 0, batch = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--kernels") && i + 1 < argc) { ++i; g_team = !strcmp(argv[i], "team"); g_grid = !strcmp(argv[i], "grid"); }
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--images") && i + 1 < argc) images = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else pos.push_back(argv[i]);
    }
    if (pos.size() < 3) {
        fprintf(stderr, "usage: %s <weights.bin> <input.bin 1x3x640x640> <output.bin 1x84x8400> [reps=10] "
                        "[--kernels 2x6|team] [--threads T] [--images P] [--batch N]\n", argv[0]);
        return 1;
    }
    const int reps = pos.size() > 3 ? atoi(pos[3]) : 10;
#ifdef _OPENMP
    omp_set_num_threads(images > 0 || batch > 0 ? 1 : threads);
#else
    if (threads > 1 || images > 1) fprintf(stderr, "warning: built without OpenMP, running 1 thread\n");
#endif
    const uint64_t c0 = rdtsc();
    load_weights(pos[0]); /* one-time: read + pack every layer's weights */
    const uint64_t c1 = rdtsc();
    const std::vector<float> image = read_file(pos[1], (size_t)3 * 640 * 640);
    std::vector<float> out((size_t)84 * 8400);

    const uint64_t c2 = rdtsc();
    forward(image.data(), out.data()); /* warm-up: allocates every buffer */
    const uint64_t c3 = rdtsc();
    const std::vector<double> flops = g_prof.flops; /* conv FLOPs per group, one forward pass */
    FILE *f = fopen(pos[2], "wb");
    if (!f || fwrite(out.data(), 4, out.size(), f) != out.size()) { fprintf(stderr, "cannot write %s\n", pos[2]); return 1; }
    fclose(f);
    printf("wrote %s (1x84x8400), %zu convs, kernels: %s\n", pos[2], g_conv.size(),
           g_team ? "team (mid-project, one per owner)" : "conv_2x6 (one 2x6 asm microkernel, bias + SiLU fused)");
    if (reps <= 0) return 0;

    const double ghz = tsc_ghz(), cyc_per_tick = 3.4 / 2.4;
    if (ghz < 2.35 || ghz > 2.45)
        fprintf(stderr, "warning: TSC runs at %.2f GHz, not ece028's 2.40; cycles and FLOPs/cycle are not comparable\n", ghz);
    auto ms = [&](double ticks) { return ticks / ghz / 1e6; };
    double conv_flops = 0;
    for (double fl : flops) conv_flops += fl;

#ifdef _OPENMP
    if (batch > 0) {
        /* one-time costs, measured cold in this process: weights (read + pack) and the first forward
           on a thread (allocates and first-touches its buffers; the main thread's is c2..c3) */
        const double load_ms = ms((double)(c1 - c0)), first_ms = ms((double)(c3 - c2));
        const int T = threads;
        std::vector<std::vector<float>> outs(T, std::vector<float>(out.size()));
        std::vector<double> warm(T);
        std::vector<double> ip, lp;
        const uint64_t w0 = rdtsc();
#pragma omp parallel num_threads(T)
        { /* other threads' first forward: their own buffers, in parallel */
            const int t = omp_get_thread_num();
            const uint64_t a = rdtsc();
            if (t) forward(image.data(), outs[t].data());
            warm[t] = (double)(rdtsc() - a);
        }
        const double warm_ms = ms((double)(rdtsc() - w0));
        std::vector<int> done(T);
        for (int r = 0; r < reps; r++) {
            /* image-parallel: N images, a shared queue (dynamic, 1 image per grab), whole network per image.
               Inner parallel regions are serialized (nested parallelism is off), so each image runs on one core. */
            std::fill(done.begin(), done.end(), 0);
            const uint64_t t0 = rdtsc();
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
            for (int i = 0; i < batch; i++) {
                const int t = omp_get_thread_num();
                forward(image.data(), outs[t].data());
                done[t]++;
            }
            ip.push_back((double)(rdtsc() - t0));
        }
        for (int t = 0; t < T; t++)
            if (done[t] && memcmp(outs[t].data(), out.data(), out.size() * 4)) { fprintf(stderr, "thread %d: output differs\n", t); return 1; }
        omp_set_num_threads(T); /* layer-parallel: same N images one after another, each layer over T */
        for (int r = 0; r < reps; r++) {
            const uint64_t t0 = rdtsc();
            for (int i = 0; i < batch; i++) forward(image.data(), out.data());
            lp.push_back((double)(rdtsc() - t0));
        }
        const double tip = ms(median(ip)), tlp = ms(median(lp));
        const double fixed = load_ms + first_ms + warm_ms;
        printf("\nbatch: %d images on %d cores, median of %d runs\n", batch, T, reps);
        printf("one-time: weights load+pack %.2f ms, first forward (main) %.2f ms, other threads' first forward %.2f ms\n",
               load_ms, first_ms, warm_ms);
        printf("image-parallel: %.2f ms total, %.3f ms/image, %.1f images/s  (with one-time: %.3f ms/image)\n",
               tip, tip / batch, batch * 1e3 / tip, (tip + fixed) / batch);
        printf("layer-parallel: %.2f ms total, %.3f ms/image, %.1f images/s\n", tlp, tlp / batch, batch * 1e3 / tlp);
        printf("images done per thread (last run):");
        for (int t = 0; t < T; t++) printf(" %d", done[t]);
        printf("\ncsv,batch,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", batch, T, tip, tlp, load_ms, first_ms, warm_ms);
        return 0;
    }
    if (images > 0) { /* weak scaling: P threads, each runs whole forwards on its own image and buffers */
        std::vector<double> round;
        std::vector<std::vector<float>> outs(images, std::vector<float>(out.size()));
#pragma omp parallel num_threads(images)
        {
            const int t = omp_get_thread_num();
            forward(image.data(), outs[t].data()); /* per-thread warm-up (thread-local buffers) */
            for (int r = 0; r < reps; r++) {
#pragma omp barrier
                uint64_t t0 = 0;
#pragma omp master
                t0 = rdtsc();
                forward(image.data(), outs[t].data());
#pragma omp barrier
#pragma omp master
                round.push_back((double)(rdtsc() - t0));
            }
        }
        for (int t = 0; t < images; t++)
            if (memcmp(outs[t].data(), out.data(), out.size() * 4)) { fprintf(stderr, "thread %d: output differs\n", t); return 1; }
        const double tt = median(round);
        printf("\nweak scaling: %d images on %d threads (one image per thread), median of %d rounds\n", images, images, reps);
        printf("round %.3f ms (all %d images), %.3f ms per image, %.1f images/s, %.1f FLOPs/cycle per core\n", ms(tt), images,
               ms(tt) / images, images * 1e3 / ms(tt), conv_flops / (tt * cyc_per_tick));
        printf("csv,weak,%s,%d,%.4f,%.4f\n", g_team ? "team" : g_grid ? "grid" : "2x6", images, ms(tt), ms(tt) / images);
        return 0;
    }
#endif
    const size_t G = g_prof.group.size();
    std::vector<std::vector<double>> per_group(G), per_kind(NKIND);
    std::vector<double> total;
    for (int r = 0; r < reps; r++) {
        std::fill(g_prof.ticks.begin(), g_prof.ticks.end(), 0);
        std::fill(g_prof.kind, g_prof.kind + NKIND, 0);
        const uint64_t t0 = rdtsc();
        forward(image.data(), out.data());
        total.push_back((double)(rdtsc() - t0));
        for (size_t g = 0; g < G; g++) per_group[g].push_back((double)g_prof.ticks[g]);
        for (int k = 0; k < NKIND; k++) per_kind[k].push_back((double)g_prof.kind[k]);
    }
    printf("\nYOLOv8n pipeline, %d thread(s), median of %d runs. TSC %.2f GHz; cycles = TSC ticks x 3.4/2.4\n", threads, reps, ghz);
    printf("FLOPs/cycle below is per run (all threads together); divide by the thread count for per core\n");
    printf("%-10s %9s %10s %8s %12s\n", "group", "ms", "Mcycles", "GFLOP", "FLOPs/cycle");
    for (size_t g = 0; g < G; g++) {
        const double t = median(per_group[g]), fl = flops[g];
        printf("%-10s %9.3f %10.2f %8.3f %12.1f\n", g_prof.group[g].c_str(), ms(t), t * cyc_per_tick / 1e6, fl / 1e9,
               fl > 0 ? fl / (t * cyc_per_tick) : 0.0);
    }
    const double tt = median(total);
    printf("%-10s %9.3f %10.2f %8.3f %12.1f\n", "total", ms(tt), tt * cyc_per_tick / 1e6, conv_flops / 1e9,
           conv_flops / (tt * cyc_per_tick));
    printf("total: median %.2f ms, min %.2f ms, mean %.2f ms per image\n", ms(tt),
           ms(*std::min_element(total.begin(), total.end())),
           ms([&] { double s = 0; for (double v : total) s += v; return s / total.size(); }()));
    printf("\nby kernel (median ms, %% of total):\n");
    const char **names = g_team ? KIND_NAME_TEAM : KIND_NAME_2X6;
    double known = 0;
    std::vector<double> km(NKIND);
    for (int k = 0; k < NKIND; k++) {
        const double t = median(per_kind[k]);
        km[k] = ms(t);
        known += t;
        if (!g_team && k == S2_BIAS_SILU) continue;
        printf("  %-50s %8.3f  %5.1f%%\n", names[k], ms(t), 100 * t / tt);
    }
    printf("  %-50s %8.3f  %5.1f%%\n", "glue (layout, upsample, concat, add, decode)", ms(tt - known), 100 * (tt - known) / tt);
    /* one machine-readable line for scripts/scaling_sweep.sh */
    printf("csv,strong,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", g_team ? "team" : g_grid ? "grid" : "2x6", threads, ms(tt), km[S1], km[S2] + km[S2_BIAS_SILU],
           km[C1X1], km[SPPF], km[DFL_SOFTMAX], ms(tt - known), conv_flops / (tt * cyc_per_tick));
    return 0;
}
