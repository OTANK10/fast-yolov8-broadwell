#include <immintrin.h>

/*
  SiLU:  y = x / (1 + exp(-x)),  n floats, n % 8 == 0, 32-byte aligned buffers.

    t = -x log2(e),  n = round(t),  f = t - n
    2^f ~ c0 + f(c1 + f(c2 + f(c3 + f(c4 + f c5))))         Horner, 5 FMAs
    2^n = (clamp(int(n), -126, 126) + 127) << 23             integer clamp, off the main chain
    d = p * 2^n + 1,  y = x / d                              1 FMA, 1 vdivps

  5 vectors (40 elements) per iteration, each step applied to all 5 before the next step.
  Registers: 3 per vector x 5 + 1 shared constant = 16 ymm. Constants are read from memory
  once per use. Peak: one vdivps (~10 cycles) per 8 elements -> 12 FLOPs/cycle (15 FLOPs/element).
*/

#define B8(v) {v, v, v, v, v, v, v, v}
static const float KF[10][8] __attribute__((aligned(32))) = {
  B8(-1.4426950408889634f),   //0 -log2(e)
  B8(-126.0f),                //1 clamp low  (tail only)
  B8( 126.0f),                //2 clamp high (tail only)
  B8(0.0013266970636323094f), //3 c5
  B8(0.009675459936261177f),  //4 c4
  B8(0.05550742521882057f),   //5 c3
  B8(0.24022121727466583f),   //6 c2
  B8(0.6931469440460205f),    //7 c1
  B8(1.0000001192092896f),    //8 c0
  B8(1.0f),                   //9 one
};
static const int KI[8]    __attribute__((aligned(32))) = B8(127);    //exponent bias
static const int KI_LO[8] __attribute__((aligned(32))) = B8(-126);   //clamp of n
static const int KI_HI[8] __attribute__((aligned(32))) = B8( 126);

/* one vector at a time, for the last n % 40 elements */
static inline __m256 silu8_mem(__m256 x, const float* k, const int* ki)
{
  __asm__("" : "+r"(k), "+r"(ki));            //opaque: forces fresh loads (memory operands)
  #define KV(j) _mm256_load_ps(k + 8 * (j))
  __m256 t = _mm256_mul_ps(x, KV(0));
  t = _mm256_max_ps(t, KV(1));
  t = _mm256_min_ps(t, KV(2));
  __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(t, n);
  __m256 p = KV(3);
  p = _mm256_fmadd_ps(p, f, KV(4));
  p = _mm256_fmadd_ps(p, f, KV(5));
  p = _mm256_fmadd_ps(p, f, KV(6));
  p = _mm256_fmadd_ps(p, f, KV(7));
  p = _mm256_fmadd_ps(p, f, KV(8));
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n),
                                _mm256_load_si256((const __m256i*)ki)), 23);
  __m256 d = _mm256_fmadd_ps(p, _mm256_castsi256_ps(e), KV(9));
  #undef KV
  return _mm256_div_ps(x, d);
}

#define K 5   //vectors per iteration

void silu(int n, float* restrict in, float* restrict out)
{
  if (n % 8 != 0) return;
  int i = 0;
  for (; i + 8 * K <= n; i += 8 * K) {
    const float* k = &KF[0][0];
    const int*  ki = KI;
    const int*  lo = KI_LO;
    const int*  hi = KI_HI;
    __asm__("" : "+r"(k), "+r"(ki), "+r"(lo), "+r"(hi));
    __m256 t[K], nn[K], f[K], p[K];
    __m256i e[K];
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
      t[j] = _mm256_mul_ps(_mm256_load_ps(&in[i + 8 * j]), _mm256_load_ps(k));
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
      nn[j] = _mm256_round_ps(t[j], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
      f[j] = _mm256_sub_ps(t[j], nn[j]);
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
      p[j] = _mm256_fmadd_ps(_mm256_load_ps(k + 24), f[j], _mm256_load_ps(k + 32));
    _Pragma("GCC unroll 8") for (int c = 5; c <= 8; ++c)
      _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
        p[j] = _mm256_fmadd_ps(p[j], f[j], _mm256_load_ps(k + 8 * c));
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j) {
      e[j] = _mm256_cvtps_epi32(nn[j]);
      e[j] = _mm256_min_epi32(_mm256_max_epi32(e[j],
               _mm256_load_si256((const __m256i*)lo)),
               _mm256_load_si256((const __m256i*)hi));
      e[j] = _mm256_slli_epi32(_mm256_add_epi32(e[j],
               _mm256_load_si256((const __m256i*)ki)), 23);
    }
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
      p[j] = _mm256_fmadd_ps(p[j], _mm256_castsi256_ps(e[j]), _mm256_load_ps(k + 72));
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)
      _mm256_store_ps(&out[i + 8 * j],
                      _mm256_div_ps(_mm256_load_ps(&in[i + 8 * j]), p[j]));
  }
  for (; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));
}
