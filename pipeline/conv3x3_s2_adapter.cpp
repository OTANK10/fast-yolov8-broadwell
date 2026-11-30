/* conv3x3_s2_adapter.cpp -- calls O'Malley's stride-2 kernel (omalley-kernel-code/kernel.c, unchanged).
 * His kernel.h declares its own conv_desc_t with the same fields as fastyolo::conv_desc_t
 * (it was written against the same contract), so this file only copies the struct across.
 * It is a separate file because kernel.h and include/common.h both define CB, ceil_div, blk_idx. */
#include "team_kernels.h"
extern "C" {
#include "kernel.h"
}

void conv3x3_s2_omalley_v3(const fastyolo::conv_desc_t *d, const float *in, const float *w, float *out) {
    const ::conv_desc_t o = {d->N, d->C, d->H, d->W, d->K, d->R, d->S, d->stride, d->pad,
                             d->OH, d->OW, d->in_halo, d->out_halo, d->fuse_silu};
    kernel_v3(&o, in, w, out); /* 2 output blocks x 6 pixels, 12 accumulators */
}
