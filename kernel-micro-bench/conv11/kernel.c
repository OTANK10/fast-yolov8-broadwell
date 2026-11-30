#include <immintrin.h>

/*
  Single-precision GEMM micro-kernels for conv as matrix multiply:  C (m x 16) += A (m x k) * B (k x 16)
    A packed column-major: m values per k step (a[p*m + i])
    B packed row-major:   16 values per k step (b[p*16 + j])
    C row-major, 16 floats per row = 2 ymm per row
  One k step: load B (2 ymm), then for each row i: broadcast a[i], 2 FMAs.

                 accumulators  B   A   registers   FMAs per k step   loads per k step
    5 x 16       10            2   1   13 of 16    10                2 + 5 = 7
    6 x 16       12            2   1   15 of 16    12                2 + 6 = 8

  FMA: latency 5, 2 per cycle -> 10 independent accumulators keep both FMA ports busy.
  5 x 16 has exactly 10 (no slack); 6 x 16 has 12. Loads (2 ports) are never the limit:
  7 per 5 cycles and 8 per 6 cycles. Peak: 2 FMA x 8 lanes x 2 FLOPs = 32 FLOPs/cycle.
  For a conv layer the bias goes into C before the call (load it into the accumulators).
*/

#define ROWS5(X) X(0) X(1) X(2) X(3) X(4)
#define ROWS6(X) X(0) X(1) X(2) X(3) X(4) X(5)

#define DECL(i)  __m256 c##i##0 = _mm256_load_ps(&c[i * 16 + 0]), c##i##1 = _mm256_load_ps(&c[i * 16 + 8]);
#define FMA(i)   a_i = _mm256_broadcast_ss(&a[p * MR + i]);                 \
                 c##i##0 = _mm256_fmadd_ps(a_i, b0, c##i##0);               \
                 c##i##1 = _mm256_fmadd_ps(a_i, b1, c##i##1);
#define STORE(i) _mm256_store_ps(&c[i * 16 + 0], c##i##0); _mm256_store_ps(&c[i * 16 + 8], c##i##1);

void conv1x1_5x16(int k, const float* restrict a, const float* restrict b, float* restrict c)
{
  enum { MR = 5 };
  ROWS5(DECL)
  __m256 b0, b1, a_i;
  for (int p = 0; p < k; p++) {
    b0 = _mm256_load_ps(&b[p * 16 + 0]);
    b1 = _mm256_load_ps(&b[p * 16 + 8]);
    ROWS5(FMA)
  }
  ROWS5(STORE)
}

void conv1x1_6x16(int k, const float* restrict a, const float* restrict b, float* restrict c)
{
  enum { MR = 6 };
  ROWS6(DECL)
  __m256 b0, b1, a_i;
  for (int p = 0; p < k; p++) {
    b0 = _mm256_load_ps(&b[p * 16 + 0]);
    b1 = _mm256_load_ps(&b[p * 16 + 8]);
    ROWS6(FMA)
  }
  ROWS6(STORE)
}