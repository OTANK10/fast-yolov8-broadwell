/* Merges every explored variant (plus the two baselines) into one table for bench.c.
   build: gcc -O3 -march=broadwell -DVARIANTS=ALL_VARIANTS -DNVARIANTS=ALL_N \
              bench.c v_all.c v_w12.c v_w34.c v_w56.c kernel.c -o sm_bench -lm          */
#include <string.h>
#include "softmax_common.h"
extern const struct variant VARIANTS_W12[], VARIANTS_W34[], VARIANTS_W56[];
extern const int NVARIANTS_W12, NVARIANTS_W34, NVARIANTS_W56;
void softmax_w1(int sides, int A, float* restrict in, float* restrict out);
void softmax_w3(int sides, int A, float* restrict in, float* restrict out);
static void w3_any(int sides, int A, float* restrict in, float* restrict out) {
  if (A % 24 == 0) softmax_w3(sides, A, in, out); else softmax_w1(sides, A, in, out);
}
struct variant ALL_VARIANTS[128];
int ALL_N;
__attribute__((constructor)) static void build_table(void) {
  ALL_VARIANTS[ALL_N++] = (struct variant){"BASE 1 wide (your softmax_w1)", softmax_w1};
  ALL_VARIANTS[ALL_N++] = (struct variant){"BASE 3 wide (your softmax_w3)", w3_any};
  for (int i = 0; i < NVARIANTS_W12; ++i) ALL_VARIANTS[ALL_N++] = VARIANTS_W12[i];
  for (int i = 0; i < NVARIANTS_W34; ++i) ALL_VARIANTS[ALL_N++] = VARIANTS_W34[i];
  for (int i = 0; i < NVARIANTS_W56; ++i) ALL_VARIANTS[ALL_N++] = VARIANTS_W56[i];
}
