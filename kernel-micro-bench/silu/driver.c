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

//FLOPs per SiLU element: mul 1, sub 1, 5 FMA 10, final FMA 2, div 1 = 15 (clamp, round, convert,
//integer add/shift not counted). Divider bound: one vdivps (~10 cycles) per 8 elements = 12 FLOPs/cycle.
#define FLOPS_EL 15
#define SILU_PEAK 12.0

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

void kernel_i5_ic(int n, float* restrict in, float* restrict out);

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

int main(void){

  float *in, *out;
  double *out_check;
  unsigned long long t0, t1, best;

  printf("cycles     : TSC ticks x %.1f / %.1f (assumes max turbo; numbers are conservative)\n",
         MAX_FREQ, BASE_FREQ);
  printf("peak       : %.0f FLOPs/cycle (2 FMA units x 8 lanes x 2)\n", PEAK_FLOPS_PER_CYCLE);
  printf("SiLU limit : %.0f FLOPs/cycle (one vdivps per 8 elements)\n\n", SILU_PEAK);
  printf("kernel_i5_ic: 5 chains x 3 registers + 1 constant\n");
  printf("%-8s %10s %8s %8s\n", "n", "FLOP/cyc", "%limit", "correct");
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

    const int calls = n >= BATCH_ELEMS ? 1 : BATCH_ELEMS / n;     //kernel calls per timed run
    //warm up (caches, page faults), then keep the fastest of RUNS
    for (int i = 0; i != n; ++i) out[i] = 0.0f;
    kernel_i5_ic(n, in, out);
    best = ~0ULL;
    for (int r = 0; r != RUNS; ++r){
      t0 = rdtsc_start();
      for (int c = 0; c != calls; ++c)
        kernel_i5_ic(n, in, out);
      t1 = rdtsc_stop();
      if (t1 - t0 < best) best = t1 - t0;
    }
    int correct = 1;
    for (int i = 0; i != n; ++i) {
      double ref = out_check[i];
      correct &= (fabs(out[i] - ref) <= 1e-5 * fmax(1.0, fabs(ref)));
    }
    double fl = FLOPS_EL * (double)calls * n / ((double)best * CYC_PER_TICK);
    printf("%-8d %10.2f %7.0f%% %8s\n", n, fl, 100.0 * fl / SILU_PEAK, correct ? "yes" : "NO");

    free(in);
    free(out);
    free(out_check);
  }
  return 0;
}
