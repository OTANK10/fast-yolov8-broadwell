/* w12: softmax kernels whose unit is W = 1 or 2 groups of 8 anchors (16 bins x 8W anchors).
   Layout in/out [sides][16][A]; any A with A % 8 == 0 (W = 2 runs a W = 1 tail for A % 16 == 8).

   All non-reference kernels are generated from one always_inline engine (unit / exp_step) whose
   int parameters are compile-time constants at every call site, so each variant is a fully
   specialised, straight-line kernel. Pass-2 "vectors" v = 0 .. 16W-1 are (bin = v / W,
   group = v % W); a step processes K consecutive vectors = K explicit independent exp chains,
   written stage by stage (all chains' round, then all chains' sub, then FMA level 1, ...).

   Constant strategies
     CR  : float constants via _mm256_set1_ps (hoisted to registers); int constants (-126, 127)
           either in registers (rint = 1) or memory operands (rint = 0).
     CM  : constants read from a table through an opaque pointer re-asserted every step (asm
           volatile, so it cannot be CSE'd/hoisted); each constant is loaded once per step and
           shared by the K chains (one "constant slot" register).
     CM0 : as CM for the polynomial, but no m*log2e register: m is kept in MEMORY (stored to the
           bin-15 row of out, which is only overwritten in the last step after it has been read),
           t = (x - [m]) * [log2e], c5 loaded straight into each chain's accumulator.
     CM0F: as CM0, but t = fma(x, [log2e], f) with f preloaded from a memory copy of -m*log2e
           (1 FP uop instead of vsubps + vmulps; x is loaded into the chain's n register).
   mlmem (with CM): m*log2e kept in memory the same way, t = fmsub(x, slot, [ml]).
   tree: pass 2 keeps no running sum; the sum is a depth-4 tree over the stored e (from L1).
   Otherwise one running sum per group; the step's chains of a group are first added pairwise.

   Registers (per chain 3: f, n -> 2^n, p -> e):
     W1 R  K=1 rint : 9 const + ml + sum + 3        = 14
     W1 R  K=2      : 7 const + ml + sum + 6        = 15
     W1 M  K=4      : slot + ml + sum + 12          = 15   (tree: 14)
     W1 M0 K=5      : 15 + sum                      = 16   (tree: 15)
     W2 R  K=2 tree : 7 const + 2 ml + 6            = 15
     W2 M  K=4 tree : slot + 2 ml + 12              = 15
     W2 M  K=4 mlmem: slot + 2 sums + 12            = 15
     W2 M0 K=4      : 12 + 2 sums                   = 14
     W2 M0 K=5 tree : 15                            = 15                                       */
#include "softmax_common.h"

#define B8(v) {v, v, v, v, v, v, v, v}
static const float KF[7][8] __attribute__((aligned(32))) = {
  B8(SM_LOG2E), B8(SM_C5), B8(SM_C4), B8(SM_C3), B8(SM_C2), B8(SM_C1), B8(SM_C0)
};
static const int KI[2][8] __attribute__((aligned(32))) = { B8(-126), B8(127) };
#undef B8

#define LD(p)    _mm256_load_ps(p)
#define ST(p, v) _mm256_store_ps((p), (v))
#define RND(t)   _mm256_round_ps((t), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
#define AI       static inline __attribute__((always_inline))

enum { CR, CM, CM0, CM0F };

/* ---------------- reference: kernel.c softmax_w1 (1 max chain, all constants in registers) ------- */
AI __m256 exp2_neg(__m256 t)
{
  const __m256  c5 = _mm256_set1_ps(SM_C5), c4 = _mm256_set1_ps(SM_C4), c3 = _mm256_set1_ps(SM_C3);
  const __m256  c2 = _mm256_set1_ps(SM_C2), c1 = _mm256_set1_ps(SM_C1), c0 = _mm256_set1_ps(SM_C0);
  const __m256i lo = _mm256_set1_epi32(-126), bias = _mm256_set1_epi32(127);
  __m256 n = RND(t);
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

static void sm_ref_w1(int sides, int A, float* restrict in, float* restrict out)
{
  const __m256 log2e = _mm256_set1_ps(SM_LOG2E);
  for (int s = 0; s < sides; ++s)
    for (int a = 0; a < A; a += 8) {
      const float* x = in  + (long)s * 16 * A + a;
      float*       y = out + (long)s * 16 * A + a;
      __m256 m = LD(x);
      for (int b = 1; b < 16; ++b) m = _mm256_max_ps(m, LD(x + (long)b * A));
      __m256 ml = _mm256_mul_ps(m, log2e), sum = _mm256_setzero_ps();
      for (int b = 0; b < 16; ++b) {
        __m256 e = exp2_neg(_mm256_fmsub_ps(LD(x + (long)b * A), log2e, ml));
        ST(y + (long)b * A, e);
        sum = _mm256_add_ps(sum, e);
      }
      __m256 r = _mm256_div_ps(_mm256_set1_ps(1.0f), sum);
      for (int b = 0; b < 16; ++b) ST(y + (long)b * A, _mm256_mul_ps(LD(y + (long)b * A), r));
    }
}

/* ---------------- engine ---------------- */
/* pass 1: P partial max chains per group (bins b = c, c+P, ...; P divides 16), W groups interleaved.
   The row pointer is advanced through an empty asm so GCC addresses rows as xp + c*A instead of
   precomputing 16 row offsets (which it then spills from GPRs). */
AI void max_pass(const float* x, long A, const int W, const int P, __m256* m)
{
  __m256 q0[4], q1[4];
  const float* xp = x;
  for (int c = 0; c < P; ++c) { q0[c] = LD(xp + c * A); if (W == 2) q1[c] = LD(xp + c * A + 8); }
  for (int b = P; b < 16; b += P) {
    xp += P * A;
    __asm__("" : "+r"(xp));
    for (int c = 0; c < P; ++c) {
      q0[c] = _mm256_max_ps(q0[c], LD(xp + c * A));
      if (W == 2) q1[c] = _mm256_max_ps(q1[c], LD(xp + c * A + 8));
    }
  }
  for (int s = 1; s < P; s *= 2)
    for (int c = 0; c + s < P; c += 2 * s) {
      q0[c] = _mm256_max_ps(q0[c], q0[c + s]);
      if (W == 2) q1[c] = _mm256_max_ps(q1[c], q1[c + s]);
    }
  m[0] = q0[0];
  if (W == 2) m[1] = q1[0];
}

AI __m256 tree16(const float* q, long A)   //sum of q[b*A], b = 0..15, depth 4
{
  __m256 a[4];
  for (int i = 0; i < 4; ++i) {
    a[i] = _mm256_add_ps(_mm256_add_ps(LD(q), LD(q + A)), _mm256_add_ps(LD(q + 2 * A), LD(q + 3 * A)));
    q += 4 * A;
    __asm__("" : "+r"(q));
  }
  return _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
}

/* one pass-2 step: K explicit exp chains on vectors v0 .. v0+K-1, where v0 is a compile-time
   index RELATIVE to the row pointers x / y (rows = bins) and mm points at the memory copy of
   m (CM0) or m*log2e (mlmem) of group g at mm + 8g. Keeping v0 a constant matters: when the
   step loop is not unrolled and v0 becomes a variable, the chains' group indices become runtime
   values and GCC moves p[] to the stack. */
AI void exp_step(const int K, const int W, const int v0, const int cs, const int rint, const int mlmem,
                 const int tree, const float* x, float* y, float* mm, const long A, const __m256* ml,
                 __m256* sum)
{
  const float* k  = &KF[0][0];
  const int*   ki = &KI[0][0];
  if (cs != CR) __asm__ __volatile__("" : "+r"(k));
  if (!(cs == CR && rint)) __asm__ __volatile__("" : "+r"(ki));
  if (cs >= CM0 || mlmem) __asm__ __volatile__("" : "+r"(mm));
#define FC(j, val) (cs == CR ? _mm256_set1_ps(val) : _mm256_load_ps(k + 8 * (j)))
#define IC(j, val) ((cs == CR && rint) ? _mm256_set1_epi32(val) : _mm256_load_si256((const __m256i*)(ki + 8 * (j))))
#define VB(j) ((v0 + (j)) / W)
#define VG(j) ((v0 + (j)) % W)
  __m256 f[5], n[5], p[5];
  __m256i e[5];
  if (cs >= CM0) {
    /* M0: GCC CSEs repeated loads of the same constant into one register (= a shared slot), so the
       memory operands are forced with inline asm: every use reads its constant / m from memory. */
#define KM(j) (*(const __m256*)(KF[j]))
#define IM(j) (*(const __m256i*)(KI[j]))
#define MM(g) (*(const __m256*)(mm + 8 * (g)))
    if (cs == CM0) {          //t = (x - [m]) * [log2e]: 2 FP uops
      for (int j = 0; j < K; ++j) {
        f[j] = LD(x + (long)VB(j) * A + 8 * VG(j));
        __asm__("vsubps %1, %0, %0" : "+x"(f[j]) : "m"(MM(VG(j))));
      }
      for (int j = 0; j < K; ++j) __asm__("vmulps %1, %0, %0" : "+x"(f[j]) : "m"(KM(0)));
    } else {                  //M0F: f = [-m*log2e] (load), f += x * [log2e]: 1 FP uop, x in n's register
      for (int j = 0; j < K; ++j) {
        n[j] = LD(x + (long)VB(j) * A + 8 * VG(j));
        __asm__ __volatile__("vmovaps %1, %0" : "=x"(f[j]) : "m"(MM(VG(j))));
      }
      for (int j = 0; j < K; ++j) __asm__("vfmadd231ps %2, %1, %0" : "+x"(f[j]) : "x"(n[j]), "m"(KM(0)));
    }
    for (int j = 0; j < K; ++j) n[j] = RND(f[j]);
    for (int j = 0; j < K; ++j) f[j] = _mm256_sub_ps(f[j], n[j]);
    for (int j = 0; j < K; ++j)   //c5 into the accumulator (volatile: else hoisted out of the loop)
      __asm__ __volatile__("vmovaps %1, %0" : "=x"(p[j]) : "m"(KM(1)));
    for (int c = 2; c <= 6; ++c)
      for (int j = 0; j < K; ++j) __asm__("vfmadd213ps %2, %1, %0" : "+x"(p[j]) : "x"(f[j]), "m"(KM(c)));
    for (int j = 0; j < K; ++j) {
      e[j] = _mm256_cvtps_epi32(n[j]);
      __asm__("vpmaxsd %1, %0, %0" : "+x"(e[j]) : "m"(IM(0)));
    }
    for (int j = 0; j < K; ++j) {
      __asm__("vpaddd %1, %0, %0" : "+x"(e[j]) : "m"(IM(1)));
      e[j] = _mm256_slli_epi32(e[j], 23);
    }
#undef KM
#undef IM
#undef MM
  } else {
    for (int j = 0; j < K; ++j)
      f[j] = _mm256_fmsub_ps(LD(x + (long)VB(j) * A + 8 * VG(j)), FC(0, SM_LOG2E), mlmem ? LD(mm + 8 * VG(j)) : ml[VG(j)]);
    for (int j = 0; j < K; ++j) n[j] = RND(f[j]);
    for (int j = 0; j < K; ++j) f[j] = _mm256_sub_ps(f[j], n[j]);
    for (int j = 0; j < K; ++j) p[j] = _mm256_fmadd_ps(FC(1, SM_C5), f[j], FC(2, SM_C4));
    for (int j = 0; j < K; ++j) p[j] = _mm256_fmadd_ps(p[j], f[j], FC(3, SM_C3));
    for (int j = 0; j < K; ++j) p[j] = _mm256_fmadd_ps(p[j], f[j], FC(4, SM_C2));
    for (int j = 0; j < K; ++j) p[j] = _mm256_fmadd_ps(p[j], f[j], FC(5, SM_C1));
    for (int j = 0; j < K; ++j) p[j] = _mm256_fmadd_ps(p[j], f[j], FC(6, SM_C0));
    for (int j = 0; j < K; ++j) e[j] = _mm256_max_epi32(_mm256_cvtps_epi32(n[j]), IC(0, -126));
    for (int j = 0; j < K; ++j) e[j] = _mm256_slli_epi32(_mm256_add_epi32(e[j], IC(1, 127)), 23);
  }
  for (int j = 0; j < K; ++j) p[j] = _mm256_mul_ps(p[j], _mm256_castsi256_ps(e[j]));
  for (int j = 0; j < K; ++j) ST(y + (long)VB(j) * A + 8 * VG(j), p[j]);
  if (!tree)
    for (int g = 0; g < W; ++g) {             //pairwise over this group's chains, then into sum[g]
      const int j0 = ((g - v0) % W + W) % W;
      const int c  = (K - j0 + W - 1) / W;    //chains of group g in this step
      if (c <= 0) continue;
#define PG(i) p[j0 + (i) * W]
      __m256 acc;                             //explicit pairwise patterns (a generic loop is not unrolled)
      if (c == 1)      acc = PG(0);
      else if (c == 2) acc = _mm256_add_ps(PG(0), PG(1));
      else if (c == 3) acc = _mm256_add_ps(_mm256_add_ps(PG(0), PG(1)), PG(2));
      else if (c == 4) acc = _mm256_add_ps(_mm256_add_ps(PG(0), PG(1)), _mm256_add_ps(PG(2), PG(3)));
      else             acc = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(PG(0), PG(1)), _mm256_add_ps(PG(2), PG(3))), PG(4));
#undef PG
      sum[g] = _mm256_add_ps(sum[g], acc);
    }
#undef FC
#undef IC
#undef VB
#undef VG
}

/* one unit: 16 bins x 8W anchors at x / y */
AI void unit(const int W, const int P, const int K, const int cs, const int rint, const int mlmem,
             const int tree, const float* x, float* y, const long A)
{
  __m256 m[2], ml[2], sum[2], r[2];
  max_pass(x, A, W, P, m);
  if (cs == CM0)
    for (int g = 0; g < W; ++g) ST(y + 15 * A + 8 * g, m[g]);
  else if (cs == CM0F)
    for (int g = 0; g < W; ++g) ST(y + 15 * A + 8 * g, _mm256_mul_ps(m[g], _mm256_set1_ps(-SM_LOG2E)));
  else {
    const float* k = &KF[0][0];
    if (cs != CR) __asm__ __volatile__("" : "+r"(k));
    for (int g = 0; g < W; ++g) {
      ml[g] = _mm256_mul_ps(m[g], cs == CR ? _mm256_set1_ps(SM_LOG2E) : LD(k));
      if (mlmem) ST(y + 15 * A + 8 * g, ml[g]);
    }
  }
  for (int g = 0; g < W; ++g) sum[g] = _mm256_setzero_ps();
  /* steps: the chain pattern repeats every PV vectors (= PV / W bins); loop over periods with
     advancing row pointers, then the remainder vectors (which always include bin 15, so the
     memory copy of m / ml in bin 15's row is read before it is overwritten). */
  const int NV = 16 * W, PV = (K % W == 0) ? K : K * W, NP = NV / PV, RV = NV % PV;
  float* mm = y + 15 * A;
  const float* xb = x;
  float*       yb = y;
  for (int it = 0; it < NP; ++it) {
    for (int s = 0; s < PV / K; ++s) exp_step(K, W, s * K, cs, rint, mlmem, tree, xb, yb, mm, A, ml, sum);
    xb += (PV / W) * A;  yb += (PV / W) * A;
    __asm__("" : "+r"(xb), "+r"(yb));
  }
  //(explicit calls, not a loop: a remainder loop is unrolled too late for SRA and its temporaries go to the stack)
  if (RV > 0) exp_step(RV < K ? RV : K, W, 0, cs, rint, mlmem, tree, xb, yb, mm, A, ml, sum);
  if (RV > K) exp_step(RV - K, W, K, cs, rint, mlmem, tree, xb, yb, mm, A, ml, sum);   //RV < 2K always
  if (tree) {
    for (int g = 0; g < W; ++g) sum[g] = tree16(y + 8 * g, A);
    __asm__ __volatile__("" ::: "memory");    //else GCC hoists pass-3 loads above the trees and spills them
  }
  for (int g = 0; g < W; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), sum[g]);
  float* yp = y;
  for (int b = 0; b < 16; ++b) {
    for (int g = 0; g < W; ++g) ST(yp + 8 * g, _mm256_mul_ps(LD(yp + 8 * g), r[g]));
    yp += A;
    __asm__("" : "+r"(yp));
  }
}

/* driver: W-wide units, W = 2 handles a trailing group of 8 with the W = 1 version (same strategy) */
AI void run(const int W, const int P, const int K, const int cs, const int rint, const int mlmem,
            const int tree, const int Kt, const int Pt, int sides, int A, float* restrict in, float* restrict out)
{
  for (int s = 0; s < sides; ++s) {
    const float* x = in  + (long)s * 16 * A;
    float*       y = out + (long)s * 16 * A;
    int a = 0;
    for (; a + 8 * W <= A; a += 8 * W) unit(W, P, K, cs, rint, mlmem, tree, x + a, y + a, A);
    if (W == 2 && a < A) unit(1, Pt, Kt, cs, rint, mlmem, tree, x + a, y + a, A);
  }
}

/*                                                 W  P  K  cs   rint mlmem tree Kt Pt */
static void sm_w1_r1   (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 1, CR,  1, 0, 0, 1, 4, S, A, i, o); }
static void sm_w1_r2   (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 2, CR,  0, 0, 0, 2, 4, S, A, i, o); }
static void sm_w1_m4   (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 4, CM,  0, 0, 0, 4, 4, S, A, i, o); }
static void sm_w1_m4t  (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 4, CM,  0, 0, 1, 4, 4, S, A, i, o); }
static void sm_w1_m05  (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 5, CM0, 0, 0, 0, 5, 4, S, A, i, o); }
static void sm_w1_m05t (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 5, CM0, 0, 0, 1, 5, 4, S, A, i, o); }
static void sm_w2_r2t  (int S, int A, float* restrict i, float* restrict o) { run(2, 2, 2, CR,  0, 0, 1, 2, 4, S, A, i, o); }
static void sm_w2_m4t  (int S, int A, float* restrict i, float* restrict o) { run(2, 2, 4, CM,  0, 0, 1, 4, 4, S, A, i, o); }
static void sm_w2_m4ml (int S, int A, float* restrict i, float* restrict o) { run(2, 2, 4, CM,  0, 1, 0, 4, 4, S, A, i, o); }
static void sm_w2_m04  (int S, int A, float* restrict i, float* restrict o) { run(2, 2, 4, CM0, 0, 0, 0, 4, 4, S, A, i, o); }
static void sm_w2_m05t (int S, int A, float* restrict i, float* restrict o) { run(2, 2, 5, CM0, 0, 0, 1, 5, 4, S, A, i, o); }
static void sm_w1_mf5  (int S, int A, float* restrict i, float* restrict o) { run(1, 4, 5, CM0F,0, 0, 0, 5, 4, S, A, i, o); }
static void sm_w2_mf5t (int S, int A, float* restrict i, float* restrict o) { run(2, 2, 5, CM0F,0, 0, 1, 5, 4, S, A, i, o); }

const struct variant VARIANTS_W12[] = {
  {"W1 R: 1 bin, 1 max, run sum (ref softmax_w1)", sm_ref_w1},
  {"W1 R: 1 bin, 4 max, run sum",                  sm_w1_r1},
  {"W1 R(int mem): 2 bins, 4 max, run sum",        sm_w1_r2},
  {"W1 M: 4 bins, 4 max, run sum",                 sm_w1_m4},
  {"W1 M: 4 bins, 4 max, tree sum",                sm_w1_m4t},
  {"W1 M0: 5 bins, 4 max, run sum",                sm_w1_m05},
  {"W1 M0: 5 bins, 4 max, tree sum",               sm_w1_m05t},
  {"W2 R(int mem): 1 bin x2 grp, 2x2 max, tree",   sm_w2_r2t},
  {"W2 M: 2 bins x2 grp, 2x2 max, tree sum",       sm_w2_m4t},
  {"W2 M: 2 bins x2 grp, ml mem, 2 run sums",      sm_w2_m4ml},
  {"W2 M0: 2 bins x2 grp, 2 run sums",             sm_w2_m04},
  {"W2 M0: 5 chains mixed grp, tree sum",          sm_w2_m05t},
  {"W1 M0f: 5 bins, -ml mem fma, run sum",         sm_w1_mf5},
  {"W2 M0f: 5 chains mixed grp, -ml fma, tree",    sm_w2_mf5t},
};
const int NVARIANTS_W12 = sizeof VARIANTS_W12 / sizeof VARIANTS_W12[0];
