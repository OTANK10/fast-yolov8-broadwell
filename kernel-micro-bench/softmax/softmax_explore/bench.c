/* Broadwell softmax benchmark: links with one or more files that define
     const struct variant VARIANTS[];  const int NVARIANTS;
   build:  gcc -O3 -march=broadwell bench.c <variants>.c -o sm_bench -lm
   run:    taskset -c 2 ./sm_bench            (all variants)
           taskset -c 2 ./sm_bench <index>    (one variant at A = 8400 for ~1e9 elements, for perf)  */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "softmax_common.h"

#define MAX_FREQ 3.4
#define BASE_FREQ 2.4
#define CYC_PER_TICK (MAX_FREQ / BASE_FREQ)   //cycles = TSC ticks x 3.4 / 2.4 (max turbo, conservative)
#define SIDES 4
#define BINS 16
#define RUNS 100
#define FLOPS_EL 16.0                          //see softmax/driver.c
#define PORT_EL_PER_CYC (8.0 / 7.5)            //15 FP-port uops per 8 elements / 2 ports

extern const struct variant VARIANTS[];
extern const int NVARIANTS;

static __inline__ unsigned long long rdtsc_start(void) {
  unsigned hi, lo; __asm__ __volatile__ ("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) :: "memory");
  return ((unsigned long long)lo) | ((unsigned long long)hi << 32);
}
static __inline__ unsigned long long rdtsc_stop(void) {
  unsigned hi, lo; __asm__ __volatile__ ("rdtscp\n\tlfence" : "=a"(lo), "=d"(hi) :: "rcx", "memory");
  return ((unsigned long long)lo) | ((unsigned long long)hi << 32);
}

static void naive(int A, const float* in, double* out) {
  for (int s = 0; s < SIDES; ++s) for (int a = 0; a < A; ++a) {
    double m = -INFINITY, sum = 0;
    for (int b = 0; b < BINS; ++b) m = fmax(m, in[((long)s * BINS + b) * A + a]);
    for (int b = 0; b < BINS; ++b) sum += exp(in[((long)s * BINS + b) * A + a] - m);
    for (int b = 0; b < BINS; ++b) out[((long)s * BINS + b) * A + a] = exp(in[((long)s * BINS + b) * A + a] - m) / sum;
  }
}
static float* make_input(int A) {
  long N = (long)SIDES * BINS * A; float* in;
  if (posix_memalign((void**)&in, 64, N * sizeof(float))) exit(1);
  srand(A);
  for (long i = 0; i < N; ++i) in[i] = 20.0f * ((float)rand() / RAND_MAX) - 10.0f;
  for (int b = 0; b < BINS; ++b) {                 //edge-case columns
    in[(long)b * A + 0] = (b == 3) ? 100.0f : -100.0f;
    in[(long)b * A + 1] = 60.0f - 12.0f * b;
    in[(long)b * A + 2] = 0.0f;
    in[(long)b * A + A - 1] = (b == 15) ? 50.0f : -50.0f; //last column (tail paths)
  }
  return in;
}
static int check(sm_fn fn, int A) {
  long N = (long)SIDES * BINS * A; float* in = make_input(A); float* out; double* ref;
  if (posix_memalign((void**)&out, 64, N * sizeof(float))) exit(1);
  ref = malloc(N * sizeof(double)); naive(A, in, ref);
  for (long i = 0; i < N; ++i) out[i] = -1.0f;
  fn(SIDES, A, in, out);
  int ok = 1; for (long i = 0; i < N; ++i) ok &= fabs(out[i] - ref[i]) <= 2e-6;
  free(in); free(out); free(ref); return ok;
}
static double measure(sm_fn fn, int A, long min_elems) {      //elements per cycle
  long N = (long)SIDES * BINS * A; float* in = make_input(A); float* out;
  if (posix_memalign((void**)&out, 64, N * sizeof(float))) exit(1);
  int calls = N >= min_elems ? 1 : (int)(min_elems / N);
  fn(SIDES, A, in, out);
  unsigned long long best = ~0ULL;
  for (int r = 0; r < RUNS; ++r) {
    unsigned long long t0 = rdtsc_start();
    for (int c = 0; c < calls; ++c) fn(SIDES, A, in, out);
    unsigned long long t1 = rdtsc_stop();
    if (t1 - t0 < best) best = t1 - t0;
  }
  free(in); free(out);
  return (double)calls * N / ((double)best * CYC_PER_TICK);
}

int main(int argc, char** argv) {
  if (argc > 1) {                                  //single-variant mode for perf stat
    int v = atoi(argv[1]);
    if (v < 0 || v >= NVARIANTS) { for (int k = 0; k < NVARIANTS; ++k) printf("%3d  %s\n", k, VARIANTS[k].name); return 1; }
    int A = 8400; long N = (long)SIDES * BINS * A; float* in = make_input(A); float* out;
    if (posix_memalign((void**)&out, 64, N * sizeof(float))) return 1;
    long reps = 1000000000L / N;
    unsigned long long t0 = rdtsc_start();
    for (long r = 0; r < reps; ++r) VARIANTS[v].fn(SIDES, A, in, out);
    unsigned long long t1 = rdtsc_stop();
    double el = (double)reps * N / ((double)(t1 - t0) * CYC_PER_TICK);
    printf("%s: %.3f el/cycle = %.2f FLOPs/cycle\n", VARIANTS[v].name, el, el * FLOPS_EL);
    return 0;
  }
  printf("cycles = TSC ticks x %.1f / %.1f (assumes max turbo; conservative)\n", MAX_FREQ, BASE_FREQ);
  printf("port limit (estimate): %.2f el/cycle = %.1f FLOPs/cycle;  machine peak 32 FLOPs/cycle\n\n",
         PORT_EL_PER_CYC, PORT_EL_PER_CYC * FLOPS_EL);
  printf("%-3s %-44s %8s %9s %9s %9s %7s\n", "#", "variant", "correct", "el/cyc", "FLOP/cyc", "FLOP/cyc", "% port");
  printf("%-3s %-44s %8s %9s %9s %9s %7s\n", "", "", "", "A=8400", "A=8400", "A=480", "A=8400");
  for (int k = 0; k < NVARIANTS; ++k) {
    int ok = check(VARIANTS[k].fn, 8400) & check(VARIANTS[k].fn, 480) & check(VARIANTS[k].fn, 1000) & check(VARIANTS[k].fn, 8);
    double e8400 = measure(VARIANTS[k].fn, 8400, 1L << 19);
    double e480  = measure(VARIANTS[k].fn, 480,  1L << 19);
    printf("%-3d %-44s %8s %9.3f %9.2f %9.2f %6.0f%%\n", k, VARIANTS[k].name, ok ? "yes" : "NO",
           e8400, e8400 * FLOPS_EL, e480 * FLOPS_EL, 100.0 * e8400 / PORT_EL_PER_CYC);
  }
  return 0;
}
