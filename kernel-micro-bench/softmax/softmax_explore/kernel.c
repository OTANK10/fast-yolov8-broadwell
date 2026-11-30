#include <immintrin.h>

/*
  Softmax over 16 bins, YOLOv8n DFL layout:  in/out [sides][16][A]   (A = 8400 anchors)
    y[s][b][a] = exp(x[s][b][a] - m) / sum_b exp(x[s][b][a] - m),  m = max_b x[s][b][a]

  SIMD: one ymm = one bin of 8 neighbouring anchors (contiguous). Each lane does its own
  softmax (no shuffles). Three passes over a unit of 16 bins:
    pass 1: m = max over bins            (vmaxps, chain per group)
    pass 2: e = exp(x - m), store e, s += e
    pass 3: r = 1 / s (one vdivps per group), y = e * r

  exp(t), t = (x - m) * log2(e) <= 0:
    n = round(t), f = t - n, 2^f ~ Horner degree 5, 2^n from exponent bits (n + 127) << 23.
    Only a LOW clamp is needed (t <= 0): n >= -126.

  Broadwell analysis per bin vector (8 elements):
    FP-port uops (p0/p1): pass 1: 1 (vmaxps) | pass 2: fmsub 1, round 2, sub 1, 5 FMA,
    cvt 1, shift 1, mul 1, add 1 = 13 | pass 3: 1 (vmulps)  -> 15 uops / 2 ports = 7.5 cycles
    -> ~1.07 elements/cycle upper bound. No divider limit (1 vdivps per 128 outputs).
    pass 1 latency: vmaxps 3 cycles, 1/cycle on p1 -> needs 3 independent max chains.
*/

static const float KF[9][8] __attribute__((aligned(32))) = {
#define B8(v) {v, v, v, v, v, v, v, v}
  B8(1.4426950408889634f),     //0 log2(e)
  B8(0.0013266970636323094f),  //1 c5
  B8(0.009675459936261177f),   //2 c4
  B8(0.05550742521882057f),    //3 c3
  B8(0.24022121727466583f),    //4 c2
  B8(0.6931469440460205f),     //5 c1
  B8(1.0000001192092896f),     //6 c0
  B8(0.0f), B8(0.0f)
};
static const int KI[2][8] __attribute__((aligned(32))) = { B8(-126), B8(127) };
#undef B8

/* ---------------- 1 wide: unit = 16 bins x 8 anchors, constants in registers ---------------- */
static inline __m256 exp2_neg(__m256 t)   //2^t for t <= 0, constants hoisted to registers
{
  const __m256  c5 = _mm256_set1_ps(0.0013266970636323094f), c4 = _mm256_set1_ps(0.009675459936261177f);
  const __m256  c3 = _mm256_set1_ps(0.05550742521882057f),   c2 = _mm256_set1_ps(0.24022121727466583f);
  const __m256  c1 = _mm256_set1_ps(0.6931469440460205f),    c0 = _mm256_set1_ps(1.0000001192092896f);
  const __m256i lo = _mm256_set1_epi32(-126), bias = _mm256_set1_epi32(127);
  __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(t, n);
  __m256 p = _mm256_fmadd_ps(c5, f, c4);
  p = _mm256_fmadd_ps(p, f, c3);
  p = _mm256_fmadd_ps(p, f, c2);
  p = _mm256_fmadd_ps(p, f, c1);
  p = _mm256_fmadd_ps(p, f, c0);
  __m256i e = _mm256_max_epi32(_mm256_cvtps_epi32(n), lo);
  e = _mm256_slli_epi32(_mm256_add_epi32(e, bias), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

void softmax_w1(int sides, int A, float* restrict in, float* restrict out)
{
  if (A % 8 != 0) return;
  const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
  for (int s = 0; s < sides; ++s)
    for (int a = 0; a < A; a += 8) {
      const float* x = in  + (long)s * 16 * A + a;
      float*       y = out + (long)s * 16 * A + a;
      //pass 1: one max chain (latency-bound: 15 x 3 cycles)
      __m256 m = _mm256_load_ps(x);
      for (int b = 1; b < 16; ++b) m = _mm256_max_ps(m, _mm256_load_ps(x + (long)b * A));
      //pass 2: exp, store, sum
      __m256 ml = _mm256_mul_ps(m, log2e), sum = _mm256_setzero_ps();
      for (int b = 0; b < 16; ++b) {
        __m256 t = _mm256_fmsub_ps(_mm256_load_ps(x + (long)b * A), log2e, ml);
        __m256 e = exp2_neg(t);
        _mm256_store_ps(y + (long)b * A, e);
        sum = _mm256_add_ps(sum, e);
      }
      //pass 3: one divide, 16 multiplies
      __m256 r = _mm256_div_ps(_mm256_set1_ps(1.0f), sum);
      for (int b = 0; b < 16; ++b)
        _mm256_store_ps(y + (long)b * A, _mm256_mul_ps(_mm256_load_ps(y + (long)b * A), r));
    }
}

/* ---------------- 3 wide: unit = 16 bins x 24 anchors (3 groups of 8) ----------------
   pass 1: 3 independent max chains (= latency 3 x throughput 1 of vmaxps).
   pass 2: the 3 groups' exps interleaved step by step. Registers per group: m*log2e, sum,
           and 3 temporaries (t->f, n->2^n, p->e) = 5; x 3 groups = 15, + 1 for the constant
           being shared = 16. Constants are read from memory (loaded once per step, used by
           the 3 groups); the empty asm stops the compiler from hoisting them into registers.
   pass 3: 3 divides, then 3 multiplies per bin.
   Requires A % 24 == 0 (8400 = 24 x 350).                                                  */
void softmax_w3(int sides, int A, float* restrict in, float* restrict out)
{
  if (A % 24 != 0) return;
  for (int s = 0; s < sides; ++s)
    for (int a = 0; a < A; a += 24) {
      const float* x = in  + (long)s * 16 * A + a;
      float*       y = out + (long)s * 16 * A + a;
      __m256 m[3], ml[3], sum[3], r[3];
      //pass 1
      for (int g = 0; g < 3; ++g) m[g] = _mm256_load_ps(x + 8 * g);
      for (int b = 1; b < 16; ++b)
        for (int g = 0; g < 3; ++g) m[g] = _mm256_max_ps(m[g], _mm256_load_ps(x + (long)b * A + 8 * g));
      //pass 2
      const float* k = &KF[0][0];
      const int*  ki = &KI[0][0];
      __asm__("" : "+r"(k), "+r"(ki));
      #define KV(j) _mm256_load_ps(k + 8 * (j))
      for (int g = 0; g < 3; ++g) { ml[g] = _mm256_mul_ps(m[g], KV(0)); sum[g] = _mm256_setzero_ps(); }
      for (int b = 0; b < 16; ++b) {
        __asm__("" : "+r"(k), "+r"(ki));          //fresh constant loads every bin
        __m256 t[3], n[3], f[3], p[3];
        __m256i e[3];
        for (int g = 0; g < 3; ++g) t[g] = _mm256_fmsub_ps(_mm256_load_ps(x + (long)b * A + 8 * g), KV(0), ml[g]);
        for (int g = 0; g < 3; ++g) n[g] = _mm256_round_ps(t[g], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        for (int g = 0; g < 3; ++g) f[g] = _mm256_sub_ps(t[g], n[g]);
        for (int g = 0; g < 3; ++g) p[g] = _mm256_fmadd_ps(KV(1), f[g], KV(2));
        for (int c = 3; c <= 6; ++c)
          for (int g = 0; g < 3; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KV(c));
        for (int g = 0; g < 3; ++g) {
          e[g] = _mm256_max_epi32(_mm256_cvtps_epi32(n[g]), _mm256_load_si256((const __m256i*)ki));
          e[g] = _mm256_slli_epi32(_mm256_add_epi32(e[g], _mm256_load_si256((const __m256i*)(ki + 8))), 23);
        }
        for (int g = 0; g < 3; ++g) {
          __m256 ex = _mm256_mul_ps(p[g], _mm256_castsi256_ps(e[g]));
          _mm256_store_ps(y + (long)b * A + 8 * g, ex);
          sum[g] = _mm256_add_ps(sum[g], ex);
        }
      }
      #undef KV
      //pass 3
      for (int g = 0; g < 3; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), sum[g]);
      for (int b = 0; b < 16; ++b)
        for (int g = 0; g < 3; ++g) {
          float* q = y + (long)b * A + 8 * g;
          _mm256_store_ps(q, _mm256_mul_ps(_mm256_load_ps(q), r[g]));
        }
    }
}

/* ---------------- 3 wide, pass 2 with a TREE sum ----------------
   Same as softmax_w3, but pass 2 no longer keeps a running sum (s += e is a chain of
   16 dependent adds, 16 x 3 = 48 cycles per group). Pass 2 only computes and stores e;
   the sum is then a balanced tree over the stored e (from L1):
       level 1: 8 independent adds, level 2: 4, level 3: 2, level 4: 1  -> depth 4 (12 cycles)
   Same 15 adds per group. Side effect: pass 2 no longer needs the 3 sum registers
   (3 groups x (m*log2e + 3 temporaries) + 1 constant slot = 13 of 16).                    */
static inline __m256 tree16(const float* q, long A)   //sum of 16 vectors q[b*A], b = 0..15
{
  #define L(b) _mm256_load_ps(q + (long)(b) * A)
  __m256 a0 = _mm256_add_ps(L(0),  L(1)),  a1 = _mm256_add_ps(L(2),  L(3));
  __m256 a2 = _mm256_add_ps(L(4),  L(5)),  a3 = _mm256_add_ps(L(6),  L(7));
  __m256 a4 = _mm256_add_ps(L(8),  L(9)),  a5 = _mm256_add_ps(L(10), L(11));
  __m256 a6 = _mm256_add_ps(L(12), L(13)), a7 = _mm256_add_ps(L(14), L(15));
  #undef L
  __m256 b0 = _mm256_add_ps(a0, a1), b1 = _mm256_add_ps(a2, a3);
  __m256 b2 = _mm256_add_ps(a4, a5), b3 = _mm256_add_ps(a6, a7);
  return _mm256_add_ps(_mm256_add_ps(b0, b1), _mm256_add_ps(b2, b3));
}

void softmax_w3t(int sides, int A, float* restrict in, float* restrict out)
{
  if (A % 24 != 0) return;
  for (int s = 0; s < sides; ++s)
    for (int a = 0; a < A; a += 24) {
      const float* x = in  + (long)s * 16 * A + a;
      float*       y = out + (long)s * 16 * A + a;
      __m256 m[3], ml[3], r[3];
      //pass 1: 3 independent max chains
      for (int g = 0; g < 3; ++g) m[g] = _mm256_load_ps(x + 8 * g);
      for (int b = 1; b < 16; ++b)
        for (int g = 0; g < 3; ++g) m[g] = _mm256_max_ps(m[g], _mm256_load_ps(x + (long)b * A + 8 * g));
      //pass 2: exp + store only (3 groups interleaved, constants from memory)
      const float* k = &KF[0][0];
      const int*  ki = &KI[0][0];
      __asm__("" : "+r"(k), "+r"(ki));
      #define KV(j) _mm256_load_ps(k + 8 * (j))
      for (int g = 0; g < 3; ++g) ml[g] = _mm256_mul_ps(m[g], KV(0));
      for (int b = 0; b < 16; ++b) {
        __asm__("" : "+r"(k), "+r"(ki));
        __m256 t[3], n[3], f[3], p[3];
        __m256i e[3];
        for (int g = 0; g < 3; ++g) t[g] = _mm256_fmsub_ps(_mm256_load_ps(x + (long)b * A + 8 * g), KV(0), ml[g]);
        for (int g = 0; g < 3; ++g) n[g] = _mm256_round_ps(t[g], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        for (int g = 0; g < 3; ++g) f[g] = _mm256_sub_ps(t[g], n[g]);
        for (int g = 0; g < 3; ++g) p[g] = _mm256_fmadd_ps(KV(1), f[g], KV(2));
        for (int c = 3; c <= 6; ++c)
          for (int g = 0; g < 3; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KV(c));
        for (int g = 0; g < 3; ++g) {
          e[g] = _mm256_max_epi32(_mm256_cvtps_epi32(n[g]), _mm256_load_si256((const __m256i*)ki));
          e[g] = _mm256_slli_epi32(_mm256_add_epi32(e[g], _mm256_load_si256((const __m256i*)(ki + 8))), 23);
        }
        for (int g = 0; g < 3; ++g)
          _mm256_store_ps(y + (long)b * A + 8 * g, _mm256_mul_ps(p[g], _mm256_castsi256_ps(e[g])));
      }
      #undef KV
      //tree sum of the stored e, then 1 / s
      for (int g = 0; g < 3; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), tree16(y + 8 * g, A));
      //pass 3
      for (int b = 0; b < 16; ++b)
        for (int g = 0; g < 3; ++g) {
          float* q = y + (long)b * A + 8 * g;
          _mm256_store_ps(q, _mm256_mul_ps(_mm256_load_ps(q), r[g]));
        }
    }
}
