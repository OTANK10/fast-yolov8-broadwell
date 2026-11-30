#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "immintrin.h"

#define MAX_FREQ 3.4
#define BASE_FREQ 2.4
//Intel(R) Xeon(R) CPU E5-2640 v4: base 2.4 GHz (= TSC rate), max turbo 3.4 GHz
//core cycles = TSC ticks * MAX_FREQ / BASE_FREQ (assumes max turbo -> numbers are conservative)
#define CYC_PER_TICK (MAX_FREQ / BASE_FREQ)

#define SIDES 4             //box sides
#define BINS  16            //softmax runs over these
#define RUNS  100           //runs per kernel and size, timed together; the average is reported
#define BATCH_ELEMS 262144  //each timed run processes at least this many elements

/* Peak of each kernel = its busiest execution unit on Broadwell, per vector of 8 elements:
     k1 max        1 vmaxps, port 1 only                    -> 1   cycle   (1 FLOP / element)
     k2 exp       10 uops on ports 0/1 (fmsub, add, 2 sub,
                     5 FMA, shift)                          -> 5   cycles (14 FLOPs / element)
     k3 normalise  vaddps + vmulps + 3/16 (1/sum: vrcpps,
                     Newton FMA, mul) on ports 0/1          -> 1.09 cycles (2 FLOPs / element)
                     (2 loads / 2 ports and 1 store / 1 port: 1.0 cycle)
   FLOPs/element (FMA = 2): max 1 | fmsub 2, f = t - n 1, Horner 10, p * 2^n 1 | sum 1, scale 1.
   The whole softmax keeps the earlier 16 FLOPs/element (max not counted), 13 uops -> 6.5 cycles. */
typedef struct { const char* name; double flops_el; double peak_cyc_vec; } info;
static const info K[7] = {{"k1 max", 1.0, 1.0}, {"k2 exp", 14.0, 5.0}, {"k3 normalise", 2.0, 2.1875 / 2},
                          {"k3 scale only (diag)", 1.0, 1.0}, {"k3 sum+1/sum, 12 wide (diag)", 1.0, 19.0 / 32.0},
                          {"k1b max + subtract", 3.0, 1.0}, {"k2b exp of t", 12.0, 4.5}};

static __inline__ unsigned long long rdtsc_start(void) {
  unsigned hi, lo;
  __asm__ __volatile__ ("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) :: "memory");
  return ( (unsigned long long)lo)|( ((unsigned long long)hi)<<32 );
}
static __inline__ unsigned long long rdtsc_stop(void) {
  unsigned hi, lo;
  __asm__ __volatile__ ("rdtscp\n\tlfence" : "=a"(lo), "=d"(hi) :: "rcx", "memory");
  return ( (unsigned long long)lo)|( ((unsigned long long)hi)<<32 );
}

void softmax_k1_max (int sides, int A, const float* restrict in, float* restrict ml);
void softmax_k2_exp (int sides, int A, const float* restrict in, const float* restrict ml, float* restrict out);
void softmax_k3_norm(int sides, int A, float* restrict out);
void diag_k3_scale(int sides, int A, float* restrict out);
void diag_k3_sum  (int sides, int A, float* restrict out);
void diag_k3_sumrcp(int sides, int A, const float* restrict out, float* restrict r);
void softmax_k1b_maxsub(int sides, int A, const float* restrict in, float* restrict out);
void softmax_k2b_exp_t (int sides, int A, float* restrict out);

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

static float *g_in, *g_out, *g_ml;
static int g_A;
static void run(int k) {
  if (k == 0) softmax_k1_max(SIDES, g_A, g_in, g_ml);
  if (k == 1) softmax_k2_exp(SIDES, g_A, g_in, g_ml, g_out);
  if (k == 2) softmax_k3_norm(SIDES, g_A, g_out);
  if (k == 3) diag_k3_scale(SIDES, g_A, g_out);
  if (k == 4) diag_k3_sumrcp(SIDES, g_A, g_out, g_ml);       //writes r into the ml buffer
  if (k == 5) softmax_k1b_maxsub(SIDES, g_A, g_in, g_out);
  if (k == 6) softmax_k2b_exp_t(SIDES, g_A, g_out);
}
static double avg_cycles(int k, int calls) {       //cycles per call: total over RUNS x calls, one timing
  unsigned long long t0 = rdtsc_start();
  for (int r = 0; r < RUNS; ++r)
    for (int c = 0; c < calls; ++c) run(k);
  unsigned long long t1 = rdtsc_stop();
  return (double)(t1 - t0) * CYC_PER_TICK / ((double)RUNS * calls);
}

int main(int argc, char** argv) {
  if (argc == 3) {                                  //perf mode: ./softmax3 <1..7> <A>  runs one kernel ~2e9 elements (4, 5 = k3 halves; 6, 7 = variant B)
    const int k = atoi(argv[1]) - 1, A = atoi(argv[2]);
    const long N = (long)SIDES * BINS * A;
    if (k < 0 || k > 6 || A < 48 || A % 48) { printf("usage: %s <1 k1 | 2 k2 | 3 k3 | 4 k3 scale only | 5 k3 sum + 1/sum | 6 k1b | 7 k2b> <A, multiple of 48>\n", argv[0]); return 1; }
    if (posix_memalign((void**)&g_in, 64, N * sizeof(float)) || posix_memalign((void**)&g_out, 64, N * sizeof(float)) ||
        posix_memalign((void**)&g_ml, 64, SIDES * A * sizeof(float))) return 1;
    g_A = A;
    for (long i = 0; i < N; ++i) g_in[i] = 20.0f * ((float)rand() / (float)RAND_MAX) - 10.0f;
    if (k >= 5) { run(5); run(6); run(2); } else { run(0); run(1); run(2); }
    const long reps = 2000000000L / N;
    unsigned long long t0 = rdtsc_start();
    for (long r = 0; r < reps; ++r) run(k);
    unsigned long long t1 = rdtsc_stop();
    const double cv = (double)(t1 - t0) * CYC_PER_TICK / reps / (N / 8.0);
    printf("%s, A = %d: %.2f cyc/vec = %.2f FLOPs/cycle (%.0f%% of peak)\n", K[k].name, A, cv,
           8.0 * K[k].flops_el / cv, 100.0 * K[k].peak_cyc_vec / cv);
    return 0;
  }
  printf("cycles : TSC ticks x %.1f / %.1f (assumes max turbo; numbers are conservative)\n", MAX_FREQ, BASE_FREQ);
  printf("layout : [%d sides][%d bins][A anchors], softmax over the bins\n", SIDES, BINS);
  printf("peak   : k1 1 cyc/vec = 8.0 FLOPs/cyc | k2 5 cyc/vec = 22.4 | k3 1.09 cyc/vec = 14.6 | softmax 6.5 cyc/vec = 19.7\n");
  printf("         variant B (subtract in k1): k1b 1 cyc/vec = 24.0 (3 FLOPs/elem) | k2b 4.5 cyc/vec = 21.3 (12 FLOPs/elem) | softmax 6.6 cyc/vec = 19.4\n");
  printf("working set: k1 = 256*A bytes, k2 = 512*A, k3 = 256*A, k1b = 512*A, k2b = 256*A  (L1 32 KiB, L2 256 KiB)\n");
  printf("k3 halves: ./softmax3 4 <A> (scale only), ./softmax3 5 <A> (sum + 1/sum)\n\n");
  printf("%-6s %-7s", "A", "ok");
  const char* hdr[7] = {"k1 max", "k2 exp", "k3 norm", "softmax A", "k1b max+sub", "k2b exp of t", "softmax B"};
  for (int k = 0; k < 7; ++k) printf(" | %-14s", hdr[k]);
  printf("\n%-14s", "");
  for (int k = 0; k < 7; ++k) printf(" | %8s %5s", "FLOP/cyc", "%pk");
  printf("\n");

  //no row stride (4A bytes) is a multiple of 4 KiB: the 16 rows never share one L1 set
  const int sizes[] = {48, 96, 192, 384, 768, 1536, 3120, 6192, 8400};
  for (unsigned si = 0; si < sizeof sizes / sizeof sizes[0]; ++si) {
    const int A = sizes[si];
    const long N = (long)SIDES * BINS * A;
    double* ref;
    if (posix_memalign((void**)&g_in,  64, N * sizeof(float)))        return 1;
    if (posix_memalign((void**)&g_out, 64, N * sizeof(float)))        return 1;
    if (posix_memalign((void**)&g_ml,  64, SIDES * A * sizeof(float))) return 1;
    if (posix_memalign((void**)&ref,   64, N * sizeof(double)))       return 1;
    g_A = A;

    //logits in [-10, 10], plus edge-case columns
    for (long i = 0; i < N; ++i) g_in[i] = 20.0f * ((float)rand() / (float)RAND_MAX) - 10.0f;
    for (int b = 0; b < BINS; ++b) {
      g_in[(long)b * A + 0] = (b == 3) ? 100.0f : -100.0f;           //one bin dominates
      g_in[(long)b * A + 1] = 60.0f - 12.0f * b;                     //spread of 180
      g_in[(long)b * A + 2] = 0.0f;                                  //all equal -> 1/16
      g_in[(long)b * A + A - 1] = (b == 15) ? 50.0f : -50.0f;        //last column (tail paths)
    }
    naive(A, g_in, ref);
    for (long i = 0; i < N; ++i) g_out[i] = -1.0f;
    run(0); run(1); run(2);
    int ok = 1;
    for (long i = 0; i < N; ++i) ok &= fabs(g_out[i] - ref[i]) <= 2e-6;
    for (long i = 0; i < N; ++i) g_out[i] = -1.0f;
    run(5); run(6); run(2);
    int okb = 1;
    for (long i = 0; i < N; ++i) okb &= fabs(g_out[i] - ref[i]) <= 2e-6;

    const int calls = N >= BATCH_ELEMS ? 1 : (int)(BATCH_ELEMS / N);
    const double vecs = (double)N / 8.0;
    double total = 0.0;
    printf("%-6d %-7s", A, ok && okb ? "yes" : (ok ? "B: NO" : "A: NO"));
    for (int k = 0; k < 3; ++k) {
      run(0); run(1); run(2);                       //valid data for every kernel
      const double cv = avg_cycles(k, calls) / vecs;
      total += cv;
      printf(" | %8.2f %4.0f%%", 8.0 * K[k].flops_el / cv, 100.0 * K[k].peak_cyc_vec / cv);
    }
    printf(" | %8.2f %4.0f%%", 8.0 * 16.0 / total, 100.0 * 6.5 / total);
    double totb = 0.0;                              //variant B: k1b, k2b, then the same k3
    for (int k = 5; k < 7; ++k) {
      run(5); run(6); run(2);
      const double cv = avg_cycles(k, calls) / vecs;
      totb += cv;
      printf(" | %8.2f %4.0f%%", 8.0 * K[k].flops_el / cv, 100.0 * K[k].peak_cyc_vec / cv);
    }
    { run(5); run(6); run(2);
      totb += avg_cycles(2, calls) / vecs;
      printf(" | %8.2f %4.0f%%", 8.0 * 16.0 / totb, 100.0 * (2.0 + 9.0 + 2.1875) / 2.0 / totb); }
    printf("\n");
    free(g_in); free(g_out); free(g_ml); free(ref);
  }
  return 0;
}