#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Softmax (V2 W6) benchmark.  build: gcc -O3 -march=broadwell kernel.c driver.c -o softmax_bench -lm
                               run:   taskset -c 2 ./softmax_bench                                   */

#define MAX_FREQ 3.4
#define BASE_FREQ 2.4
//Intel(R) Xeon(R) CPU E5-2640 v4: core cycles = TSC ticks * MAX_FREQ / BASE_FREQ (assumes max turbo,
//so FLOPs/cycle can only be under-reported)
#define CYC_PER_TICK (MAX_FREQ / BASE_FREQ)
#define SIDES 4             //box sides (YOLOv8n DFL)
#define BINS  16            //softmax runs over these
#define RUNS  100           //timed runs per size; the total is averaged
#define BATCH_ELEMS 262144  //each timed run processes at least this many elements
#define FLOPS_EL 16.0       //fmsub 2, f = t - n 1, Horner 10, p * 2^n 1, sum 1, scale 1
#define PEAK (8.0 * FLOPS_EL / 6.5)   //13 port-0/1 uops per vector / 2 ports = 6.5 cycles -> 19.7

void softmax(int sides, int A, const float* restrict in, float* restrict out);

static __inline__ unsigned long long rdtsc_start(void) {
  unsigned hi, lo;
  __asm__ __volatile__ ("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) :: "memory");
  return ((unsigned long long)lo) | (((unsigned long long)hi) << 32);
}
static __inline__ unsigned long long rdtsc_stop(void) {
  unsigned hi, lo;
  __asm__ __volatile__ ("rdtscp\n\tlfence" : "=a"(lo), "=d"(hi) :: "rcx", "memory");
  return ((unsigned long long)lo) | (((unsigned long long)hi) << 32);
}

//double-precision reference, layout [sides][16][A]
static void naive(int A, const float* in, double* out)
{
  for (int s = 0; s < SIDES; ++s)
    for (int a = 0; a < A; ++a) {
      double m = -INFINITY, sum = 0.0;
      for (int b = 0; b < BINS; ++b) m = fmax(m, in[((long)s * BINS + b) * A + a]);
      for (int b = 0; b < BINS; ++b) sum += exp(in[((long)s * BINS + b) * A + a] - m);
      for (int b = 0; b < BINS; ++b)
        out[((long)s * BINS + b) * A + a] = exp(in[((long)s * BINS + b) * A + a] - m) / sum;
    }
}

int main(void)
{
  printf("cycles = TSC ticks x %.1f / %.1f (assumes max turbo); peak %.1f FLOPs/cycle (6.5 cycles per vector)\n",
         MAX_FREQ, BASE_FREQ, PEAK);
  printf("layout [%d sides][%d bins][A anchors]; working set 512*A bytes (in + out)\n\n", SIDES, BINS);
  printf("%6s %10s %8s %8s\n", "A", "FLOP/cyc", "%peak", "correct");

  //no row stride (4A bytes) is a multiple of 4 KiB, so the 16 rows of a unit never share one L1 set
  const int sizes[] = {8, 48, 96, 200, 400, 800, 1600, 3200, 6400, 8400};
  for (unsigned si = 0; si < sizeof sizes / sizeof sizes[0]; ++si) {
    const int A = sizes[si];
    const long N = (long)SIDES * BINS * A;
    float *in, *out;
    double* ref;
    if (posix_memalign((void**)&in, 64, N * sizeof(float)) || posix_memalign((void**)&out, 64, N * sizeof(float)) ||
        posix_memalign((void**)&ref, 64, N * sizeof(double))) return 1;

    //logits in [-10, 10], plus edge-case columns
    for (long i = 0; i < N; ++i) in[i] = 20.0f * ((float)rand() / (float)RAND_MAX) - 10.0f;
    for (int b = 0; b < BINS; ++b) {
      in[(long)b * A + 0] = (b == 3) ? 100.0f : -100.0f;               //one bin dominates
      if (A > 1) in[(long)b * A + 1] = 60.0f - 12.0f * b;              //spread of 180
      if (A > 2) in[(long)b * A + 2] = 0.0f;                           //all equal -> 1/16
      in[(long)b * A + A - 1] = (b == 15) ? 50.0f : -50.0f;            //last column (tail path)
    }
    naive(A, in, ref);
    for (long i = 0; i < N; ++i) out[i] = -1.0f;
    softmax(SIDES, A, in, out);
    int ok = 1;
    for (long i = 0; i < N; ++i) ok &= fabs(out[i] - ref[i]) <= 2e-6;

    const int calls = N >= BATCH_ELEMS ? 1 : (int)(BATCH_ELEMS / N);
    softmax(SIDES, A, in, out);                                         //warm-up
    unsigned long long t0 = rdtsc_start();
    for (int r = 0; r < RUNS; ++r)
      for (int c = 0; c < calls; ++c) softmax(SIDES, A, in, out);
    unsigned long long t1 = rdtsc_stop();
    const double fl = FLOPS_EL * (double)RUNS * calls * N / ((double)(t1 - t0) * CYC_PER_TICK);
    printf("%6d %10.2f %7.0f%% %8s\n", A, fl, 100.0 * fl / PEAK, ok ? "yes" : "NO");
    free(in); free(out); free(ref);
  }
  return 0;
}
