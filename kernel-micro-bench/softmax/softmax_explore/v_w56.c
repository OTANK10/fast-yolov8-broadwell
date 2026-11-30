/* w56: softmax kernels whose unit is 5 or 6 groups of 8 anchors (40 / 48 anchors per unit).
   Layout in/out [sides][16 bins][A], A % 8 == 0. See softmax_common.h and ../kernel.c.

   Building blocks (all always_inline, G = groups is a compile-time constant after inlining):
     p1       pass 1, G independent vmaxps chains (memory operands)
     p2_M     pass 2, w3 style: G <= 3 groups interleaved, m*log2e + running sum in registers,
              constants from memory, loaded once per bin step (shared slot)
     p2_M0    pass 2, no sum: m*log2e and every constant read from memory per use
              (G groups x 3 temporaries f, n/2^n, p = 15 regs for G = 5)
     p2_P     pass 2, "2^n via out": 2^n is stored into the output slot right after the
              rounding and re-read as the memory operand of the final vmulps, so a chain only
              holds f and p during the polynomial -> 2 regs / chain. Optional running sum.
              Constants M0 (memory per use) or R (registers).
     tree_r   r = 1 / (balanced tree sum over the 16 stored e)
     p3       y = e * r;  p31 = pass 3 of this unit fused with pass 1 of the next unit.
   m*log2e that must survive a sub-chunk / is read from memory lives in a small stack buffer
   accessed through a laundered pointer (one store per group per unit, and in the M0 / P
   kernels one memory-operand read per vector, by design).                                   */
#include "softmax_common.h"

#define AI static inline __attribute__((always_inline))
#define UNR _Pragma("GCC unroll 16")
#define RND (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
#define LAUNDER(p) __asm__("" : "+r"(p))
/* new pointer value that depends on the memory it points to (orders stores before later loads,
   and stops the compiler from forwarding stored values in registers) */
#define REFRESH(p, nfl) __asm__("" : "+r"(p) : "m"(*(const float(*)[nfl])(p)))
#define MEMBAR() __asm__ __volatile__("" ::: "memory")

#define B8(v) {v, v, v, v, v, v, v, v}
static const float KF[7][8] __attribute__((aligned(32))) = {
  B8(SM_LOG2E), B8(SM_C5), B8(SM_C4), B8(SM_C3), B8(SM_C2), B8(SM_C1), B8(SM_C0) };
static const int KI[2][8] __attribute__((aligned(32))) = { B8(-126), B8(127) };
#undef B8

/* constants: shared slot (one load per bin step, CSE'd within the step) */
#define KV(j)  _mm256_load_ps(k + 8 * (j))
#define KIV(j) _mm256_load_si256((const __m256i*)(ki + 8 * (j)))
/* constants: per use (M0) - every use gets a fresh pointer -> fresh load, folded as mem operand */
#define KM(j)  ({ LAUNDER(k);  _mm256_load_ps(k + 8 * (j)); })
#define KIM(j) ({ LAUNDER(ki); _mm256_load_si256((const __m256i*)(ki + 8 * (j))); })

/* ------------------------------------------------------------------ pass 1 / pass 3 */
AI void p1(const float* x, long A, int G, __m256* m)
{
  UNR for (int g = 0; g < G; ++g) m[g] = _mm256_load_ps(x + 8 * g);
  for (int b = 1; b < 16; ++b)
    UNR for (int g = 0; g < G; ++g) m[g] = _mm256_max_ps(m[g], _mm256_load_ps(x + b * A + 8 * g));
}

AI void p3(float* y, long A, int G, const __m256* r)
{
  for (int b = 0; b < 16; ++b)
    UNR for (int g = 0; g < G; ++g) {
      float* q = y + b * A + 8 * g;
      _mm256_store_ps(q, _mm256_mul_ps(_mm256_load_ps(q), r[g]));
    }
}

/* pass 3 of this unit (y, r) fused with pass 1 of the next unit (xn -> m) */
AI void p31(float* y, const float* xn, long A, int G, const __m256* r, __m256* m)
{
  UNR for (int g = 0; g < G; ++g) {
    m[g] = _mm256_load_ps(xn + 8 * g);
    _mm256_store_ps(y + 8 * g, _mm256_mul_ps(_mm256_load_ps(y + 8 * g), r[g]));
  }
  for (int b = 1; b < 16; ++b)
    UNR for (int g = 0; g < G; ++g) {
      float* q = y + b * A + 8 * g;
      _mm256_store_ps(q, _mm256_mul_ps(_mm256_load_ps(q), r[g]));
      m[g] = _mm256_max_ps(m[g], _mm256_load_ps(xn + b * A + 8 * g));
    }
}

AI __m256 tree16(const float* q, long A)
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

AI void tree_r(const float* y, long A, int G, __m256* r)
{
  UNR for (int g = 0; g < G; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), tree16(y + 8 * g, A));
}

AI void sum_r(int G, const __m256* s, __m256* r)
{
  UNR for (int g = 0; g < G; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), s[g]);
}

/* m -> m*log2e into the stack buffer bp[g*8] (G stores), then refresh bp */
#define STASH_ML(bp, G, m, off) do {                                                      \
    UNR for (int g_ = 0; g_ < (G); ++g_)                                                  \
      _mm256_store_ps((bp) + 8 * ((off) + g_), _mm256_mul_ps((m)[g_], _mm256_set1_ps(SM_LOG2E))); \
    REFRESH(bp, 72);                                                                      \
  } while (0)

/* ------------------------------------------------------------------ pass 2 kernels */
/* w3 style: ml and running sum in registers, constants from memory, shared slot. G <= 3 */
AI void p2_M(const float* x, float* y, long A, int G, const __m256* ml, __m256* sum)
{
  const float* k = &KF[0][0];
  const int*  ki = &KI[0][0];
  UNR for (int g = 0; g < G; ++g) sum[g] = _mm256_setzero_ps();
  for (int b = 0; b < 16; ++b) {
    LAUNDER(k); LAUNDER(ki);
    const float* xr = x + b * A;
    float*       yr = y + b * A;
    __m256 t[8], n[8], f[8], p[8];
    __m256i e[8];
    UNR for (int g = 0; g < G; ++g) t[g] = _mm256_fmsub_ps(_mm256_load_ps(xr + 8 * g), KV(0), ml[g]);
    UNR for (int g = 0; g < G; ++g) n[g] = _mm256_round_ps(t[g], RND);
    UNR for (int g = 0; g < G; ++g) f[g] = _mm256_sub_ps(t[g], n[g]);
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(KV(1), f[g], KV(2));
    for (int c = 3; c <= 6; ++c)
      UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KV(c));
    UNR for (int g = 0; g < G; ++g) {
      e[g] = _mm256_max_epi32(_mm256_cvtps_epi32(n[g]), KIV(0));
      e[g] = _mm256_slli_epi32(_mm256_add_epi32(e[g], KIV(1)), 23);
    }
    UNR for (int g = 0; g < G; ++g) {
      __m256 ex = _mm256_mul_ps(p[g], _mm256_castsi256_ps(e[g]));
      _mm256_store_ps(yr + 8 * g, ex);
      sum[g] = _mm256_add_ps(sum[g], ex);
    }
  }
}

/* M0, no sum: ml from the buffer, every constant a memory operand. G <= 5 (3 regs / chain) */
AI void p2_M0(const float* x, float* y, long A, int G, const float* mlb)
{
  const float* k = &KF[0][0];
  const int*  ki = &KI[0][0];
  for (int b = 0; b < 16; ++b) {
    LAUNDER(mlb);
    const float* xr = x + b * A;
    float*       yr = y + b * A;
    __m256 t[8], n[8], f[8], p[8];
    __m256i e[8];
    UNR for (int g = 0; g < G; ++g)
      t[g] = _mm256_fmsub_ps(_mm256_load_ps(xr + 8 * g), KM(0), _mm256_load_ps(mlb + 8 * g));
    UNR for (int g = 0; g < G; ++g) n[g] = _mm256_round_ps(t[g], RND);
    UNR for (int g = 0; g < G; ++g) f[g] = _mm256_sub_ps(t[g], n[g]);
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(KM(1), f[g], KM(2));
    for (int c = 3; c <= 6; ++c)
      UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KM(c));
    UNR for (int g = 0; g < G; ++g) {
      e[g] = _mm256_max_epi32(_mm256_cvtps_epi32(n[g]), KIM(0));
      e[g] = _mm256_slli_epi32(_mm256_add_epi32(e[g], KIM(1)), 23);
    }
    UNR for (int g = 0; g < G; ++g)
      _mm256_store_ps(yr + 8 * g, _mm256_mul_ps(p[g], _mm256_castsi256_ps(e[g])));
  }
}

/* "2^n via out": 2 regs per chain during the polynomial. RUN: running sum in registers.
   KS: constant strategy, KS_M0 = memory per use, KS_R = registers, KS_M = shared slot per step.
   ml always from the buffer. */
enum { KS_M0 = 0, KS_R = 1, KS_M = 2 };
AI void p2_P(const float* x, float* y, long A, int G, const float* mlb, __m256* sum, int RUN, int KS)
{
  const float* k = &KF[0][0];
  const int*  ki = &KI[0][0];
  const __m256  r_l2e = _mm256_set1_ps(SM_LOG2E);
  const __m256  r_c5 = _mm256_set1_ps(SM_C5), r_c4 = _mm256_set1_ps(SM_C4), r_c3 = _mm256_set1_ps(SM_C3);
  const __m256  r_c2 = _mm256_set1_ps(SM_C2), r_c1 = _mm256_set1_ps(SM_C1), r_c0 = _mm256_set1_ps(SM_C0);
  const __m256i r_lo = _mm256_set1_epi32(-126), r_bias = _mm256_set1_epi32(127);
  #define KP(j, rr)  (KS == KS_R ? (rr) : KS == KS_M ? KV(j)  : KM(j))
  #define KIP(j, rr) (KS == KS_R ? (rr) : KS == KS_M ? KIV(j) : KIM(j))
  if (RUN) UNR for (int g = 0; g < G; ++g) sum[g] = _mm256_setzero_ps();
  for (int b = 0; b < 16; ++b) {
    LAUNDER(mlb);
    if (KS == KS_M) { LAUNDER(k); LAUNDER(ki); }
    const float* xr = x + b * A;
    float*       yr = y + b * A;
    __m256 t[8], n[8], f[8], p[8];
    UNR for (int g = 0; g < G; ++g)
      t[g] = _mm256_fmsub_ps(_mm256_load_ps(xr + 8 * g), KP(0, r_l2e), _mm256_load_ps(mlb + 8 * g));
    UNR for (int g = 0; g < G; ++g) n[g] = _mm256_round_ps(t[g], RND);
    UNR for (int g = 0; g < G; ++g) f[g] = _mm256_sub_ps(t[g], n[g]);
    UNR for (int g = 0; g < G; ++g) {
      __m256i e = _mm256_max_epi32(_mm256_cvtps_epi32(n[g]), KIP(0, r_lo));
      e = _mm256_slli_epi32(_mm256_add_epi32(e, KIP(1, r_bias)), 23);
      _mm256_store_si256((__m256i*)(yr + 8 * g), e);              //2^n parked in the output slot
    }
    MEMBAR();                                                     //keep 2^n in memory
    if (KS == KS_M) { LAUNDER(k); LAUNDER(ki); }                  //fresh constants after the barrier
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(KP(1, r_c5), f[g], KP(2, r_c4));
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KP(3, r_c3));
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KP(4, r_c2));
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KP(5, r_c1));
    UNR for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], KP(6, r_c0));
    UNR for (int g = 0; g < G; ++g) {
      __m256 ex = _mm256_mul_ps(p[g], _mm256_load_ps(yr + 8 * g));
      _mm256_store_ps(yr + 8 * g, ex);
      if (RUN) sum[g] = _mm256_add_ps(sum[g], ex);
    }
  }
  #undef KP
  #undef KIP
}

/* ------------------------------------------------------------------ tail (< W groups) */
AI void unit_small(const float* x, float* y, long A, int G)
{
  __m256 m[3], ml[3], s[3], r[3];
  p1(x, A, G, m);
  UNR for (int g = 0; g < G; ++g) ml[g] = _mm256_mul_ps(m[g], _mm256_set1_ps(SM_LOG2E));
  p2_M(x, y, A, G, ml, s);
  sum_r(G, s, r);
  p3(y, A, G, r);
}

static void tail_w56(const float* x, float* y, long A, int ng)
{
  for (; ng >= 3; ng -= 3, x += 24, y += 24) unit_small(x, y, A, 3);
  if (ng == 2) unit_small(x, y, A, 2);
  else if (ng == 1) unit_small(x, y, A, 1);
}

#define SIDE_LOOP(W)                                                   \
  if (A % 8 != 0) return;                                              \
  const long L = A;                                                    \
  const int nu = (A / 8) / (W), rem = (A / 8) % (W);                   \
  float buf[72] __attribute__((aligned(32)));                          \
  for (int s_ = 0; s_ < sides; ++s_) {                                 \
    const float* xs = in  + (long)s_ * 16 * L;                         \
    float*       ys = out + (long)s_ * 16 * L;

#define SIDE_END(W)                                                    \
    tail_w56(xs + (long)nu * (W) * 8, ys + (long)nu * (W) * 8, L, rem);\
  }

/* ================================================================== variants */

/* A: W6, pass 1 x6, then 2 chunks of 3 groups (pass 2 M + pass 3 per chunk) */
static void w6_M_2x3(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(6)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 48;
    float*       y = ys + u * 48;
    __m256 m[6], ml[3], s[3], r[3];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 6, m);
    STASH_ML(bp, 3, m + 3, 0);
    UNR for (int g = 0; g < 3; ++g) ml[g] = _mm256_mul_ps(m[g], _mm256_set1_ps(SM_LOG2E));
    p2_M(x, y, L, 3, ml, s); sum_r(3, s, r); p3(y, L, 3, r);
    UNR for (int g = 0; g < 3; ++g) ml[g] = _mm256_load_ps(bp + 8 * g);
    p2_M(x + 24, y + 24, L, 3, ml, s); sum_r(3, s, r); p3(y + 24, L, 3, r);
  }
  SIDE_END(6)
}

/* B: W5, pass 1 x5, chunks of 3 + 2 groups */
static void w5_M_3p2(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(5)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 40;
    float*       y = ys + u * 40;
    __m256 m[5], ml[3], s[3], r[3];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 5, m);
    STASH_ML(bp, 2, m + 3, 0);
    UNR for (int g = 0; g < 3; ++g) ml[g] = _mm256_mul_ps(m[g], _mm256_set1_ps(SM_LOG2E));
    p2_M(x, y, L, 3, ml, s); sum_r(3, s, r); p3(y, L, 3, r);
    UNR for (int g = 0; g < 2; ++g) ml[g] = _mm256_load_ps(bp + 8 * g);
    p2_M(x + 24, y + 24, L, 2, ml, s); sum_r(2, s, r); p3(y + 24, L, 2, r);
  }
  SIDE_END(5)
}

/* C: W5 M0, 5 chains in pass 2, tree sum */
static void w5_M0_x5_tree(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(5)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 40;
    float*       y = ys + u * 40;
    __m256 m[5], r[5];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 5, m);
    STASH_ML(bp, 5, m, 0);
    p2_M0(x, y, L, 5, bp);
    tree_r(y, L, 5, r);
    p3(y, L, 5, r);
  }
  SIDE_END(5)
}

/* D: W5 M0, 5 chains, 2^n via out, running sum (5 x (f, p, s) = 15 regs) */
static void w5_M0_x5_pow_run(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(5)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 40;
    float*       y = ys + u * 40;
    __m256 m[5], s[5], r[5];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 5, m);
    STASH_ML(bp, 5, m, 0);
    p2_P(x, y, L, 5, bp, s, 1, KS_M0);
    sum_r(5, s, r);
    p3(y, L, 5, r);
  }
  SIDE_END(5)
}

/* E: W6 M0, 6 chains, 2^n via out, tree sum (6 x (f, p) = 12 regs) */
static void w6_M0_x6_pow_tree(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(6)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 48;
    float*       y = ys + u * 48;
    __m256 m[6], r[6], dummy[6];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 6, m);
    STASH_ML(bp, 6, m, 0);
    p2_P(x, y, L, 6, bp, dummy, 0, KS_M0);
    MEMBAR();
    tree_r(y, L, 6, r);
    p3(y, L, 6, r);
  }
  SIDE_END(6)
}

/* F: as A, plus pass 3 of unit u fused with pass 1 of unit u+1 */
static void w6_M_2x3_fused(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(6)
  if (nu > 0) {
    __m256 m[6];
    p1(xs, L, 6, m);
    for (int u = 0; u < nu; ++u) {
      const float* x = xs + u * 48;
      float*       y = ys + u * 48;
      __m256 ml[3], s[3], r[6];
      float* bp = buf; LAUNDER(bp);
      STASH_ML(bp, 3, m + 3, 0);
      UNR for (int g = 0; g < 3; ++g) ml[g] = _mm256_mul_ps(m[g], _mm256_set1_ps(SM_LOG2E));
      p2_M(x, y, L, 3, ml, s); sum_r(3, s, r);
      UNR for (int g = 0; g < 3; ++g) _mm256_store_ps(bp + 24 + 8 * g, r[g]);   //park r of chunk 1
      REFRESH(bp, 72);
      UNR for (int g = 0; g < 3; ++g) ml[g] = _mm256_load_ps(bp + 8 * g);
      p2_M(x + 24, y + 24, L, 3, ml, s); sum_r(3, s, r + 3);
      UNR for (int g = 0; g < 3; ++g) r[g] = _mm256_load_ps(bp + 24 + 8 * g);
      if (u + 1 < nu) p31(y, x + 48, L, 6, r, m);
      else            p3(y, L, 6, r);
    }
  }
  SIDE_END(6)
}

/* G: as C, plus pass 3 of unit u fused with pass 1 of unit u+1 */
static void w5_M0_x5_tree_fused(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(5)
  if (nu > 0) {
    __m256 m[5];
    p1(xs, L, 5, m);
    for (int u = 0; u < nu; ++u) {
      const float* x = xs + u * 40;
      float*       y = ys + u * 40;
      __m256 r[5];
      float* bp = buf; LAUNDER(bp);
      STASH_ML(bp, 5, m, 0);
      p2_M0(x, y, L, 5, bp);
      tree_r(y, L, 5, r);
      if (u + 1 < nu) p31(y, x + 40, L, 5, r, m);
      else            p3(y, L, 5, r);
    }
  }
  SIDE_END(5)
}

/* H: as E, plus pass 3 of unit u fused with pass 1 of unit u+1 */
static void w6_M0_x6_pow_fused(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(6)
  if (nu > 0) {
    __m256 m[6];
    p1(xs, L, 6, m);
    for (int u = 0; u < nu; ++u) {
      const float* x = xs + u * 48;
      float*       y = ys + u * 48;
      __m256 r[6], dummy[6];
      float* bp = buf; LAUNDER(bp);
      STASH_ML(bp, 6, m, 0);
      p2_P(x, y, L, 6, bp, dummy, 0, KS_M0);
      MEMBAR();
      tree_r(y, L, 6, r);
      if (u + 1 < nu) p31(y, x + 48, L, 6, r, m);
      else            p3(y, L, 6, r);
    }
  }
  SIDE_END(6)
}

/* I: W6 R, constants in registers (9), 2 chunks of 3 chains with 2^n via out, tree sum */
static void w6_R_2x3_pow_tree(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(6)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 48;
    float*       y = ys + u * 48;
    __m256 m[6], r[3], dummy[3];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 6, m);
    STASH_ML(bp, 6, m, 0);
    p2_P(x, y, L, 3, bp, dummy, 0, KS_R);
    MEMBAR();
    tree_r(y, L, 3, r); p3(y, L, 3, r);
    p2_P(x + 24, y + 24, L, 3, bp + 24, dummy, 0, KS_R);
    MEMBAR();
    tree_r(y + 24, L, 3, r); p3(y + 24, L, 3, r);
  }
  SIDE_END(6)
}

/* J: as E with constants in one shared slot per step (M) */
static void w6_M_x6_pow_tree(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(6)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 48;
    float*       y = ys + u * 48;
    __m256 m[6], r[6], dummy[6];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 6, m);
    STASH_ML(bp, 6, m, 0);
    p2_P(x, y, L, 6, bp, dummy, 0, KS_M);
    MEMBAR();
    tree_r(y, L, 6, r);
    p3(y, L, 6, r);
  }
  SIDE_END(6)
}

/* K: as D with constants in one shared slot per step (M): 5 x (f, p, s) + slot = 16 */
static void w5_M_x5_pow_run(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(5)
  for (int u = 0; u < nu; ++u) {
    const float* x = xs + u * 40;
    float*       y = ys + u * 40;
    __m256 m[5], s[5], r[5];
    float* bp = buf; LAUNDER(bp);
    p1(x, L, 5, m);
    STASH_ML(bp, 5, m, 0);
    p2_P(x, y, L, 5, bp, s, 1, KS_M);
    sum_r(5, s, r);
    p3(y, L, 5, r);
  }
  SIDE_END(5)
}

/* L: as D (W5 M0 2^n-out running sum), plus pass 3 fused with the next unit's pass 1 */
static void w5_M0_x5_pow_run_fused(int sides, int A, float* restrict in, float* restrict out)
{
  SIDE_LOOP(5)
  if (nu > 0) {
    __m256 m[5];
    p1(xs, L, 5, m);
    for (int u = 0; u < nu; ++u) {
      const float* x = xs + u * 40;
      float*       y = ys + u * 40;
      __m256 s[5], r[5];
      float* bp = buf; LAUNDER(bp);
      STASH_ML(bp, 5, m, 0);
      p2_P(x, y, L, 5, bp, s, 1, KS_M0);
      sum_r(5, s, r);
      if (u + 1 < nu) p31(y, x + 40, L, 5, r, m);
      else            p3(y, L, 5, r);
    }
  }
  SIDE_END(5)
}

const struct variant VARIANTS_W56[] = {
  {"W6 M: p1 x6, p2/3 2x(3 grp), run sum",        w6_M_2x3},
  {"W5 M: p1 x5, p2/3 3+2 grp, run sum",          w5_M_3p2},
  {"W5 M0: p2 x5, m mem, tree sum",               w5_M0_x5_tree},
  {"W5 M0: p2 x5, 2^n via out, run sum",          w5_M0_x5_pow_run},
  {"W6 M0: p2 x6, 2^n via out, tree sum",         w6_M0_x6_pow_tree},
  {"W6 M: 2x(3 grp) run, p3+p1(next) fused",      w6_M_2x3_fused},
  {"W5 M0: p2 x5 tree, p3+p1(next) fused",        w5_M0_x5_tree_fused},
  {"W6 M0: p2 x6 2^n-out tree, p3+p1 fused",      w6_M0_x6_pow_fused},
  {"W6 R: p2 2x(3 grp) 2^n-out, tree sum",        w6_R_2x3_pow_tree},
  {"W6 M: p2 x6, 2^n via out, tree sum",          w6_M_x6_pow_tree},
  {"W5 M: p2 x5, 2^n via out, run sum",           w5_M_x5_pow_run},
  {"W5 M0: p2 x5 2^n-out run, p3+p1 fused",       w5_M0_x5_pow_run_fused},
};
const int NVARIANTS_W56 = sizeof VARIANTS_W56 / sizeof VARIANTS_W56[0];
