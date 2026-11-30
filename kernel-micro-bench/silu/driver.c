#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "immintrin.h"

#define MAX_FREQ 3.4
#define BASE_FREQ 2.4
//Intel(R) Xeon(R) CPU E5-2640 v4: base 2.4 GHz (= TSC rate), max turbo 3.4 GHz
//core cycles = TSC ticks * MAX_FREQ / BASE_FREQ. This assumes the core runs at max turbo;
//if it actually runs slower (AVX code often does), cycles are over-counted, so
//elements/cycle and FLOPs/cycle are UNDER-reported (conservative).
#define CYC_PER_TICK (MAX_FREQ / BASE_FREQ)

#define RUNS 200          //timed runs per size; the minimum is reported
#define BATCH_ELEMS 65536 //each timed run calls the kernel enough times to process at least
                          //this many elements, so short arrays are not dominated by the
                          //~30-cycle cost of reading the counter

//theoretical peak, single precision, one Broadwell core:
//  2 FMA units x 8 float lanes x 2 FLOPs (multiply + add) = 32 FLOPs/cycle
#define PEAK_FLOPS_PER_CYCLE 32.0

//FLOPs per SiLU element: add/sub/mul/div = 1, FMA = 2.
//Not counted: min/max clamp, round, float<->int convert, integer add/shift.
//  A horner : -x*log2e, t-n, 5 FMA, p*2^n, 1+e, x/d        = 1+1+10+1+1+1 = 15
//  B estrin : same + f*f                                   = 16
//  C estrin, integer clamp: same as B                      = 16
//  H horner with constants in memory: same as A            = 15
#define CHAIN_REPS 100000
#define DIV_REPS   100000

//timing routine for reading the time stamp counter
static __inline__ unsigned long long rdtsc(void) {
  unsigned hi, lo;
  __asm__ __volatile__ ("rdtsc" : "=a"(lo), "=d"(hi));
  return ( (unsigned long long)lo)|( ((unsigned long long)hi)<<32 );
}

//serialized versions for timing short regions: plain rdtsc can execute before
//earlier instructions finish (out of order), so a short kernel looks too fast.
//start: lfence waits for everything before it, then read the counter.
//stop : rdtscp waits for everything before it to finish; lfence keeps later code out.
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

void kernel
(
 int             n,
 float* restrict in,
 float* restrict out
 );

void kernel_estrin
(
 int             n,
 float* restrict in,
 float* restrict out
 );

void kernel_estrin_iclamp
(
 int             n,
 float* restrict in,
 float* restrict out
 );

//Horner, constants in memory; 1, 2, 4 vectors per iteration; 4 interleaved
void kernel_mem1 (int n, float* restrict in, float* restrict out);
void kernel_mem2 (int n, float* restrict in, float* restrict out);
void kernel_mem4 (int n, float* restrict in, float* restrict out);
void kernel_mem4i(int n, float* restrict in, float* restrict out);
//generic interleaved Horner: K = 2, 3, 4 vectors; _ic = integer clamp off the main chain
void kernel_i2   (int n, float* restrict in, float* restrict out);
void kernel_i3   (int n, float* restrict in, float* restrict out);
void kernel_i4   (int n, float* restrict in, float* restrict out);
void kernel_i4_ic(int n, float* restrict in, float* restrict out);
void kernel_i5   (int n, float* restrict in, float* restrict out);
void kernel_i5_ic(int n, float* restrict in, float* restrict out);
void kernel_i5_nc(int n, float* restrict in, float* restrict out);
void kernel_h1_ic(int n, float* restrict in, float* restrict out);
void kernel_i5_em(int n, float* restrict in, float* restrict out);
void kernel_i6_em(int n, float* restrict in, float* restrict out);
void kernel_i7_em(int n, float* restrict in, float* restrict out);

void kernel_chain(int reps, float* restrict v);
void kernel_chain_estrin(int reps, float* restrict v);
void kernel_chain_estrin_iclamp(int reps, float* restrict v);

typedef void (*kernel_fn)(int, float* restrict, float* restrict);
typedef void (*chain_fn)(int, float* restrict);

void probe_div
(
 int             reps,
 float* restrict v
 );


void naive
(
 int             n,
 float* restrict in,
 double* restrict out
 ){

  for (int i = 0; i != n; ++i)
    {
      double x = in[i];
      out[i] = x / (1.0 + exp(-x));
    }

}

//variants in the throughput table: all Horner, 15 FLOPs per element
#define NV 8
static const char* names[NV] = {"A regs x1", "1 chain regs iclamp", "i4 int clamp", "i5 int clamp", "i5 NO clamp",
                                "i5 2^n via out", "i6 2^n via out", "i7 2^n via out"};
static const kernel_fn kernels[NV] = {kernel, kernel_h1_ic, kernel_i4_ic, kernel_i5_ic, kernel_i5_nc,
                                      kernel_i5_em, kernel_i6_em, kernel_i7_em};

//single-variant mode, for perf counters:
//  ./silu_bench <variant> [n] [out_offset_floats]
//runs one variant for ~1e9 elements so `perf stat` sees only that kernel.
//out_offset_floats shifts the output buffer (e.g. 16) to test 4K aliasing.
static int run_one(int v, int n, int off)
{
  float *in, *outb;
  if (posix_memalign((void**) &in, 64, n * sizeof(float))) return 1;
  if (posix_memalign((void**) &outb, 64, (n + off) * sizeof(float))) return 1;
  float* out = outb + off;
  for (int i = 0; i != n; ++i) in[i] = 20.0f * ((float) rand() / (float) RAND_MAX) - 10.0f;
  const long reps = 1000000000L / n;
  unsigned long long t0 = rdtsc_start();
  for (long r = 0; r != reps; ++r) kernels[v](n, in, out);
  unsigned long long t1 = rdtsc_stop();
  double cyc = (double)(t1 - t0) * CYC_PER_TICK;
  double el  = (double)reps * n / cyc;
  printf("%s, n = %d, out offset = %d floats: %.3f el/cycle = %.2f FLOPs/cycle\n",
         names[v], n, off, el, el * 15);
  free(in); free(outb);
  return 0;
}

int main(int argc, char** argv){

  if (argc > 1){
    int v = atoi(argv[1]);
    if (v < 0 || v >= NV){
      for (int k = 0; k != NV; ++k) printf("  %d  %s\n", k, names[k]);
      return 1;
    }
    int n   = argc > 2 ? atoi(argv[2]) : 4096;
    int off = argc > 3 ? atoi(argv[3]) : 0;
    if (n % 8 != 0 || off % 8 != 0){ printf("n and offset must be multiples of 8\n"); return 1; }
    return run_one(v, n, off);
  }

  float *in, *out;
  double *out_check;

  unsigned long long t0, t1, best;

  float *v;
  if (posix_memalign((void**) &v, 64, 8 * sizeof(float))) return 1;

  //1. cycle conversion: fixed at MAX_FREQ (conservative, see top of file)
  const double cyc_per_tick = CYC_PER_TICK;
  printf("cycles     : TSC ticks x %.1f / %.1f (assumes max turbo; numbers are conservative)\n",
         MAX_FREQ, BASE_FREQ);

  //2. divider throughput: cycles per vdivps ymm
  for (int i = 0; i != 8; ++i) v[i] = 0.7f;
  probe_div(1000, v);
  unsigned long long dbest = ~0ULL;
  for (int r = 0; r != 5; ++r){
    t0 = rdtsc_start();
    probe_div(DIV_REPS, v);
    t1 = rdtsc_stop();
    if (t1 - t0 < dbest) dbest = t1 - t0;
  }
  double div_cyc = (double)dbest * cyc_per_tick / (12.0 * DIV_REPS);
  printf("divider    : %.2f cycles per vdivps ymm   [instruction tables: ~10]\n", div_cyc);

  //3. SiLU latency per variant: one dependent chain
  //3a. latency of the Horner chain (same math in every variant below)
  const char* lnames[1]     = {"A horner"};
  const int   analytic_L[1] = {66};
  chain_fn    chains[1]     = {kernel_chain};
  for (int k = 0; k != 1; ++k){
    for (int i = 0; i != 8; ++i) v[i] = 0.5f;
    chains[k](1000, v);
    unsigned long long lbest = ~0ULL;                 //best of 5: an interruption only inflates one
    for (int r = 0; r != 5; ++r){
      t0 = rdtsc_start();
      chains[k](CHAIN_REPS, v);
      t1 = rdtsc_stop();
      if (t1 - t0 < lbest) lbest = t1 - t0;
    }
    double per = (double)lbest * cyc_per_tick / CHAIN_REPS;
    printf("latency %-20s: %5.1f cycles per vector   [analytical L = %d]\n", lnames[k], per - 3.0, analytic_L[k]);
  }
  printf("\n");

  const int flops_el[NV] = {15, 15, 15, 15, 15, 15, 15, 15};

  //4. throughput, in elements/cycle and FLOPs/cycle (cycles at the measured clock)
  //   SiLU ceiling: one divide per 8 elements -> 8 / div_cyc elements/cycle
  printf("peak       : %.0f FLOPs/cycle (2 FMA units x 8 lanes x 2)\n", PEAK_FLOPS_PER_CYCLE);
  printf("SiLU limit : %.3f elements/cycle (one divide per 8 elements)"
         " = %.1f FLOPs/cycle\n\n",
         8.0 / div_cyc, 8.0 / div_cyc * flops_el[0]);
  printf("FLOPs/cycle (el/cycle = FLOPs/cycle / 15)\n");
  printf("%-8s", "n");
  for (int k = 0; k != NV; ++k) printf(" %22s", names[k]);
  printf("  correct (per column)\n");

  for (int n = 8; n <= (1 << 13); n *= 2){

    //create memory aligned buffers
    if (posix_memalign((void**) &in, 64, n * sizeof(float))) return 1;
    if (posix_memalign((void**) &out, 64, n * sizeof(float))) return 1;
    if (posix_memalign((void**) &out_check, 64, n * sizeof(double))) return 1;

    //initialize input in [-10, 10] (typical pre-activation range), plus extremes
    //(YOLOv8n SiLU inputs reach about -121 .. +104)
    for (int i = 0; i != n; ++i){
      in[i] = 20.0f * ((float) rand() / (float) RAND_MAX) - 10.0f;
    }
    const float extremes[8] = {-150.0f, -121.0f, -88.5f, -50.0f, 50.0f, 88.5f, 104.0f, 150.0f};
    for (int i = 0; i != 8; ++i) in[i] = extremes[i];

    naive(n, in, out_check);

    int correct[NV];
    double cyc_vec[NV];
    const int calls = n >= BATCH_ELEMS ? 1 : BATCH_ELEMS / n;     //kernel calls per timed run
    for (int variant = 0; variant != NV; ++variant){
      //warm up (caches, page faults), then keep the fastest of RUNS
      for (int i = 0; i != n; ++i) out[i] = 0.0f;
      kernels[variant](n, in, out);
      best = ~0ULL;
      for (int r = 0; r != RUNS; ++r){
        t0 = rdtsc_start();

        for (int c = 0; c != calls; ++c)
          kernels[variant](n, in, out);

        t1 = rdtsc_stop();
        if (t1 - t0 < best) best = t1 - t0;
      }
      correct[variant] = 1;
      for (int i = 0; i != n; ++i) {
        double ref = out_check[i];
        correct[variant] &= (fabs(out[i] - ref) <= 1e-5 * fmax(1.0, fabs(ref)));
      }
      cyc_vec[variant] = (double)best * cyc_per_tick / ((double)calls * (n / 8));
    }

    printf("%-8d", n);
    for (int k = 0; k != NV; ++k){
      double el = 8.0 / cyc_vec[k];                    //elements per cycle
      printf(" %22.2f", el * flops_el[k]);
    }
    printf("  ");
    for (int k = 0; k != NV; ++k) printf("%d", correct[k]);
    printf("\n");

    free(in);
    free(out);
    free(out_check);
  }

  printf("\n(\"i5 NO clamp\" is expected to show 0 in the correct column: the test input\n"
         " includes |x| > 87, where the exponent bits wrap without the clamp.)\n");
  free(v);
  return 0;
}