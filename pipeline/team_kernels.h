/* team_kernels.h -- the C kernels from the team branches, as the pipeline calls them.
 * Their sources are compiled unchanged (see CMakeLists.txt, target yolov8n). */
#pragma once
#include "common.h"

extern "C" {
/* simon/kernels: kernel-micro-bench/conv11/kernel.c
 * C (6 x 16) += A (6 x k) * B (k x 16); A column-major (6 per k step), B row-major (16 per k step),
 * C row-major (16 per row). 12 accumulators. */
void conv1x1_6x16(int k, const float *a, const float *b, float *c);
/* simon/kernels: kernel-micro-bench/silu/kernel.c   out = x / (1 + exp(-x)), n % 8 == 0, 32-byte aligned */
void silu(int n, float *in, float *out);
/* simon/kernels: kernel-micro-bench/softmax/kernel.c   softmax over 16 bins, layout [sides][16][A], A % 8 == 0 */
void softmax(int sides, int A, const float *in, float *out);
}

/* omalley/conv3x3-s2: omalley-kernel-code/kernel.c, kernel_v3 (2x6 tile), through
 * pipeline/conv3x3_s2_adapter.cpp. Conv only: no bias, no SiLU (the kernel starts its
 * accumulators at zero). NCHW8c in/out with halo, team-packed weights. */
void conv3x3_s2_omalley_v3(const fastyolo::conv_desc_t *d, const float *in, const float *w, float *out);
