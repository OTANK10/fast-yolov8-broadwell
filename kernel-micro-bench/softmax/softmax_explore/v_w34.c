/* w34: softmax variants whose unit is W = 3 or 4 groups of 8 anchors (24 / 32 anchors).
   Layout in/out [sides][16 bins][A]. Every kernel handles any A % 8 == 0: full W-group units,
   then a tail of 2-group / 1-group units (shared, out-of-line).

   All variants are instances of one always-inline template (compile-time parameters):
     G     groups per unit (W)
     C     explicit exp chains per pass-2 step. Exps are ordered j = b*G + g (bin-major); a step
           takes C consecutive j, so C = G is "G groups x 1 bin", C = 2G is "x 2 bins", and C
           not a multiple of G gives "flat" chains that straddle bins.
     P     bins per rolled pass-2 iteration (P*G % C == 0); 16 % P leftover bins form one
           extra block after the loop (C = 5: P = 5, 3 iterations + 1 bin).
     CS    constant strategy in pass 2:
             KR  registers: _mm256_set1_ps, GCC hoists all 9 constants (log2e, c5..c0, -126, 127)
             KM  memory + ONE shared slot: each constant is loaded once per step into a register
                 made opaque with asm("+x"), so GCC cannot fold it back into per-use memory
                 operands, and is shared by the C chains (c5 / c4 are still per-chain memory
                 operands: c5 is loaded straight into each accumulator, c4 is a memory operand)
             KM0 memory operand per use: k is laundered before EVERY use, so every FMA / vpmaxsd
                 / vpaddd reads its constant from memory, no shared register at all.
           NB: without the asm("+x") GCC turns "load once per step, use C times" into C memory
           operands, i.e. the existing kernel.c softmax_w3/w3t actually compile as KM0.
     MLMEM m*log2e: 0 = one register per group, 1 = stored to an aligned stack buffer and read
           back as a memory operand every step (pointer laundered so it really is reloaded).
     RUN   1 = running sum per group in pass 2, 0 = tree sum over the stored e (L1 reload).
     SUB   2 = pass 2 + divide + pass 3 done for 2 sub-chunks of G/2 groups each (pass 1 for all
           G groups; m*log2e of the sub-chunk is reloaded from the stack buffer into registers).
   Pass 1: G independent vmaxps chains (rolled, 3 bins / iteration, pointer increments).
   Pass 3: G divides, then G multiplies per bin (rolled).                                     */
#include "softmax_common.h"

#define AL static inline __attribute__((always_inline))
#define LAUNDER(p) __asm__("" : "+r"(p))
#define OPAQUE(v)  __asm__("" : "+x"(v))
enum { KR, KM, KM0 };

static const float KF[7][8] __attribute__((aligned(32))) = {
#define B8(v) {v, v, v, v, v, v, v, v}
  B8(SM_LOG2E), B8(SM_C5), B8(SM_C4), B8(SM_C3), B8(SM_C2), B8(SM_C1), B8(SM_C0)
};
static const int KI[2][8] __attribute__((aligned(32))) = { B8(-126), B8(127) };
#undef B8
static const float KVAL[7] = { SM_LOG2E, SM_C5, SM_C4, SM_C3, SM_C2, SM_C1, SM_C0 };
static const int   KIVAL[2] = { -126, 127 };

/* KMEM(j): constant j from memory, fresh pointer -> folded into the using instruction */
#define KMEM(j)  ({ LAUNDER(k);  _mm256_load_ps(k + 8 * (j)); })
#define KIMEM(j) ({ LAUNDER(ki); _mm256_load_si256((const __m256i*)(ki + 8 * (j))); })
/* KSTAGE(j): the per-step shared value (KR: hoisted register, KM: opaque slot, KM0: unused) */
#define KSTAGE(j) ({ __m256 v_ = _mm256_setzero_ps();                                         \
    if (CS == KR) v_ = _mm256_set1_ps(KVAL[j]);                                              \
    if (CS == KM) { v_ = _mm256_load_ps(k + 8 * (j)); OPAQUE(v_); }                          \
    v_; })
#define KISTAGE(j) ({ __m256i v_ = _mm256_setzero_si256();                                    \
    if (CS == KR) v_ = _mm256_set1_epi32(KIVAL[j]);                                          \
    if (CS == KM) { v_ = _mm256_load_si256((const __m256i*)(ki + 8 * (j))); OPAQUE(v_); }    \
    v_; })
#define KUSE(j, s)  (CS == KM0 ? KMEM(j)  : (s))
#define KIUSE(j, s) (CS == KM0 ? KIMEM(j) : (s))

/* one pass-2 block: NB bins x G groups = NB*G exps, in steps of C explicit chains */
AL void block2(const int G, const int C, const int NB, const int CS, const int MLMEM, const int RUN,
               const float* x, float* y, long A, const __m256* ml, const float** mlbp, __m256* sum,
               const float** kp, const int** kip)
{
  //k, ki, mlb are laundered in place and handed back, so the asm chain is loop-carried and
  //GCC cannot hoist the launders out of the rolled loop (it would spill ~30 pointers)
  const float* k = *kp;
  const int*  ki = *kip;
  const float* mlb = *mlbp;
  const int NE = NB * G;
  #pragma GCC unroll 64
  for (int j0 = 0; j0 < NE; j0 += C) {
    if (CS != KR) { LAUNDER(k); LAUNDER(ki); }       //fresh constant loads every step
    if (MLMEM) LAUNDER(mlb);
    const int CC = NE - j0 < C ? NE - j0 : C;
    __m256 t[8], n[8], f[8], p[8], ks;
    __m256i e[8], kis;
    ks = KSTAGE(0);
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c) {
      const int b = (j0 + c) / G, g = (j0 + c) % G;
      __m256 xv = _mm256_load_ps(x + (long)b * A + 8 * g);
      t[c] = _mm256_fmsub_ps(xv, KUSE(0, ks), MLMEM ? _mm256_load_ps(mlb + 8 * g) : ml[g]);
    }
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c) n[c] = _mm256_round_ps(t[c], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c) f[c] = _mm256_sub_ps(t[c], n[c]);
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c)                     //c5 straight into the accumulator, c4 operand
      p[c] = CS == KR ? _mm256_fmadd_ps(_mm256_set1_ps(SM_C5), f[c], _mm256_set1_ps(SM_C4))
                      : _mm256_fmadd_ps(KMEM(1), f[c], KMEM(2));
    #pragma GCC unroll 4
    for (int q = 3; q <= 6; ++q) {
      ks = KSTAGE(q);
      #pragma GCC unroll 8
      for (int c = 0; c < CC; ++c) p[c] = _mm256_fmadd_ps(p[c], f[c], KUSE(q, ks));
    }
    kis = KISTAGE(0);
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c) e[c] = _mm256_max_epi32(_mm256_cvtps_epi32(n[c]), KIUSE(0, kis));
    kis = KISTAGE(1);
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c) e[c] = _mm256_slli_epi32(_mm256_add_epi32(e[c], KIUSE(1, kis)), 23);
    #pragma GCC unroll 8
    for (int c = 0; c < CC; ++c) {
      const int b = (j0 + c) / G, g = (j0 + c) % G;
      __m256 ex = _mm256_mul_ps(p[c], _mm256_castsi256_ps(e[c]));
      _mm256_store_ps(y + (long)b * A + 8 * g, ex);
      if (RUN) sum[g] = _mm256_add_ps(sum[g], ex);
    }
  }
  *kp = k; *kip = ki; *mlbp = mlb;
}

/* pass 2 over G groups: rolled loop of P-bin blocks, then a 16 % P-bin remainder block */
AL void pass2(const int G, const int C, const int P, const int CS, const int MLMEM, const int RUN,
              const float* x, float* y, long A, const __m256* ml, const float* mlb, __m256* sum)
{
  const float* k = &KF[0][0];
  const int*  ki = &KI[0][0];
  int bb = 0;
  #pragma GCC unroll 1
  for (; bb + P <= 16; bb += P, x += P * A, y += P * A)
    block2(G, C, P, CS, MLMEM, RUN, x, y, A, ml, &mlb, sum, &k, &ki);
  if (16 % P) block2(G, C, 16 % P, CS, MLMEM, RUN, x, y, A, ml, &mlb, sum, &k, &ki);
}

/* one unit: 16 bins x 8G anchors */
AL void unit(const int G, const int C, const int P, const int CS, const int MLMEM, const int RUN,
             const int SUB, const float* x, float* y, long A)
{
  __m256 m[4], ml[4];
  float mlbuf[32] __attribute__((aligned(32)));
  //pass 1: G independent max chains, rolled 5 x 3 bins
  #pragma GCC unroll 4
  for (int g = 0; g < G; ++g) m[g] = _mm256_load_ps(x + 8 * g);
  const float* xp = x + A;
  #pragma GCC unroll 1
  for (int b = 1; b < 16; b += 3, xp += 3 * A) {
    #pragma GCC unroll 3
    for (int i = 0; i < 3; ++i) {
      #pragma GCC unroll 4
      for (int g = 0; g < G; ++g) m[g] = _mm256_max_ps(m[g], _mm256_load_ps(xp + (long)i * A + 8 * g));
    }
  }
  float* mw = mlbuf;
  LAUNDER(mw);
  #pragma GCC unroll 4
  for (int g = 0; g < G; ++g) {
    ml[g] = _mm256_mul_ps(m[g], _mm256_set1_ps(SM_LOG2E));
    if (MLMEM || SUB > 1) _mm256_store_ps(mw + 8 * g, ml[g]);
  }
  const int GS = G / SUB;
  #pragma GCC unroll 2
  for (int s = 0; s < SUB; ++s) {
    const float* xs = x + 8 * GS * s;
    float* ys = y + 8 * GS * s;
    __m256 mls[4], sum[4], r[4];
    const float* mr = mw + 8 * GS * s;
    LAUNDER(mr);
    #pragma GCC unroll 4
    for (int g = 0; g < GS; ++g) {
      mls[g] = SUB > 1 ? _mm256_load_ps(mr + 8 * g) : ml[g];
      sum[g] = _mm256_setzero_ps();
    }
    //pass 2
    pass2(GS, C, P, CS, MLMEM, RUN, xs, ys, A, mls, mr, sum);
    //1 / sum (tree: 4 x (4-bin tree) over the stored e)
    if (!RUN) {
      const float* q = ys;
      #pragma GCC unroll 1
      for (int bb = 0; bb < 16; bb += 4, q += 4 * A) {
        #pragma GCC unroll 4
        for (int g = 0; g < GS; ++g) {
          #define L(i) _mm256_load_ps(q + (long)(i) * A + 8 * g)
          __m256 s4 = _mm256_add_ps(_mm256_add_ps(L(0), L(1)), _mm256_add_ps(L(2), L(3)));
          #undef L
          sum[g] = bb ? _mm256_add_ps(sum[g], s4) : s4;
        }
      }
    }
    #pragma GCC unroll 4
    for (int g = 0; g < GS; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), sum[g]);
    //pass 3
    float* yp = ys;
    #pragma GCC unroll 1
    for (int b = 0; b < 16; ++b, yp += A) {
      #pragma GCC unroll 4
      for (int g = 0; g < GS; ++g)
        _mm256_store_ps(yp + 8 * g, _mm256_mul_ps(_mm256_load_ps(yp + 8 * g), r[g]));
    }
  }
}

/* tail: remaining anchors (< 8W) as 2-group / 1-group units */
__attribute__((noinline)) static void w34_tail(const float* x, float* y, long A, int rem)
{
  for (; rem >= 16; rem -= 16, x += 16, y += 16) unit(2, 2, 1, KM0, 0, 1, 1, x, y, A);
  for (; rem >= 8;  rem -= 8,  x += 8,  y += 8)  unit(1, 1, 1, KM0, 0, 1, 1, x, y, A);
}

#define KERNEL(name, G, C, P, CS, MLMEM, RUN, SUB)                                          \
__attribute__((noinline)) static void name##_side(const float* x, float* y, int A)          \
{                                                                                           \
  int a = 0;                                                                                \
  for (; a + 8 * (G) <= A; a += 8 * (G)) unit(G, C, P, CS, MLMEM, RUN, SUB, x + a, y + a, A); \
  if (a < A) w34_tail(x + a, y + a, A, A - a);                                              \
}                                                                                           \
static void name(int sides, int A, float* restrict in, float* restrict out)                 \
{                                                                                           \
  if (A % 8 != 0) return;                                                                   \
  for (int s = 0; s < sides; ++s) name##_side(in + (long)s * 16 * A, out + (long)s * 16 * A, A); \
}

/*                 name             G  C   P  CS   MLMEM RUN SUB      pass-2 ymm budget        */
KERNEL(w3_m_run,                    3, 3,  1, KM,  0,    1,  1)    //3 ml + 3 s + 9 + 1 slot = 16
KERNEL(w3_m0_run,                   3, 3,  1, KM0, 0,    1,  1)    //3 ml + 3 s + 9 = 15
KERNEL(w3_m0_tree,                  3, 3,  1, KM0, 0,    0,  1)    //3 ml + 9 = 12
KERNEL(w3_m_c4_tree,                3, 4,  4, KM,  0,    0,  1)    //3 ml + 12 + 1 = 16
KERNEL(w3_m_c5_tree_mlmem,          3, 5,  5, KM,  1,    0,  1)    //15 + 1 = 16
KERNEL(w3_r_c2_tree_mlmem,          3, 2,  2, KR,  1,    0,  1)    //9 consts + 6 = 15
KERNEL(w4_m0_run_mlmem,             4, 4,  1, KM0, 1,    1,  1)    //4 s + 12 = 16
KERNEL(w4_m_tree_mlmem,             4, 4,  1, KM,  1,    0,  1)    //12 + 1 = 13
KERNEL(w4_m_c5_tree_mlmem,          4, 5,  5, KM,  1,    0,  1)    //15 + 1 = 16
KERNEL(w4_m_sub2x2_run_mlmem,       4, 4,  2, KM,  1,    1,  2)    //2 s + 12 + 1 = 15
KERNEL(w4_m0_sub2x2_run,            4, 4,  2, KM0, 0,    1,  2)    //2 ml + 2 s + 12 = 16

const struct variant VARIANTS_W34[] = {
  {"W3 M: 3 grp x1 bin, run sum",                  w3_m_run},
  {"W3 M0: 3 grp x1 bin, run sum (=w3 as built)",  w3_m0_run},
  {"W3 M0: 3 grp x1 bin, tree sum (=w3t)",         w3_m0_tree},
  {"W3 M: 4 chains flat, tree sum",                w3_m_c4_tree},
  {"W3 M: 5 chains flat, tree sum, ml mem",        w3_m_c5_tree_mlmem},
  {"W3 R: 2 chains flat, tree sum, ml mem",        w3_r_c2_tree_mlmem},
  {"W4 M0: 4 grp x1 bin, run sum, ml mem",         w4_m0_run_mlmem},
  {"W4 M: 4 grp x1 bin, tree sum, ml mem",         w4_m_tree_mlmem},
  {"W4 M: 5 chains flat, tree sum, ml mem",        w4_m_c5_tree_mlmem},
  {"W4 M: 2x(2 grp x2 bin), run sum, ml mem",      w4_m_sub2x2_run_mlmem},
  {"W4 M0: 2x(2 grp x2 bin), run sum",             w4_m0_sub2x2_run},
};
const int NVARIANTS_W34 = sizeof VARIANTS_W34 / sizeof VARIANTS_W34[0];
