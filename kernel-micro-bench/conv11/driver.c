#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define MAX_FREQ 3.4
#define BASE_FREQ 2.4
//Intel(R) Xeon(R) CPU E5-2640 v4: core cycles = TSC ticks * MAX_FREQ / BASE_FREQ (assumes max turbo)
#define CYC_PER_TICK (MAX_FREQ / BASE_FREQ)
#define CALLS 10000      //calls per k, timed together; the average per call is reported
#define PEAK 32.0        //2 FMA units x 8 lanes x 2 FLOPs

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

void conv1x1_5x16(int k, const float* restrict a, const float* restrict b, float* restrict c);
void conv1x1_6x16(int k, const float* restrict a, const float* restrict b, float* restrict c);
typedef void (*kfn)(int, const float* restrict, const float* restrict, float* restrict);

//A column-major (m per k step), B row-major (16 per k step), C row-major; reference in double
static void naive(int m, int n, int k, const float* a, const float* b, double* c)
{
  for (int p = 0; p < k; ++p)
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        c[i * n + j] += (double)a[p * m + i] * (double)b[p * n + j];
}

static void run(const char* name, kfn f, int m)
{
  const int n = 16;
  printf("%s\n%6s %6s %6s %10s %8s %8s\n", name, "m", "n", "k", "FLOP/cyc", "%peak", "correct");
  for (int k = 32; k <= 512; k += 32) {
    float *a, *b, *c, *c0;
    double* ref;
    if (posix_memalign((void**)&a, 64, m * k * sizeof(float)) || posix_memalign((void**)&b, 64, n * k * sizeof(float)) ||
        posix_memalign((void**)&c, 64, m * n * sizeof(float)) || posix_memalign((void**)&c0, 64, m * n * sizeof(float)) ||
        posix_memalign((void**)&ref, 64, m * n * sizeof(double))) exit(1);
    for (int i = 0; i < m * k; ++i) a[i] = (float)rand() / (float)RAND_MAX;
    for (int i = 0; i < n * k; ++i) b[i] = (float)rand() / (float)RAND_MAX;
    for (int i = 0; i < m * n; ++i) { c0[i] = (float)rand() / (float)RAND_MAX; c[i] = c0[i]; ref[i] = c0[i]; }  //C = bias-like start

    naive(m, n, k, a, b, ref);
    f(k, a, b, c);
    int ok = 1;
    for (int i = 0; i < m * n; ++i) ok &= fabs(c[i] - ref[i]) <= 1e-5 * fabs(ref[i]) + 1e-6;

    f(k, a, b, c);                                          //warm-up
    unsigned long long t0 = rdtsc_start();
    for (int r = 0; r < CALLS; ++r) f(k, a, b, c);
    unsigned long long t1 = rdtsc_stop();
    double cyc = (double)(t1 - t0) * CYC_PER_TICK / CALLS;
    double fl = 2.0 * m * n * k / cyc;
    printf("%6d %6d %6d %10.2f %7.0f%% %8d\n", m, n, k, fl, 100.0 * fl / PEAK, ok);
    free(a); free(b); free(c); free(c0); free(ref);
  }
  printf("\n");
}

int main(void)
{
  printf("cycles = TSC ticks x %.1f / %.1f (assumes max turbo); peak %.0f FLOPs/cycle\n\n", MAX_FREQ, BASE_FREQ, PEAK);
  run("5 x 16 (10 accumulators)", conv1x1_5x16, 5);
  run("6 x 16 (12 accumulators)", conv1x1_6x16, 6);
  return 0;
}