#include <immintrin.h>

/*
  Softmax over 16 bins as three separate kernels. Layout: in/out [sides][16][A], A % 8 == 0.
    y[b] = exp(x[b] - m) / sum_b exp(x[b] - m),   m = max_b x[b],  per (side, anchor) column.

  Each kernel streams the whole tensor once and is built around the one execution unit that
  limits it on Broadwell. One ymm = one bin of 8 neighbouring anchors (8 independent softmaxes).

  k1  max          ml[s][a] = max_b x[s][b][a] * log2(e)
                   per vector: 1 vmaxps (port 1 only, 1/cycle, latency 3)
                   -> peak 1 cycle/vector. 3 x 8 kernel: 3 chains (= latency 3 x 1/cycle),
                   24 anchors per unit, 15 bin steps fully unrolled.
  k2  exp          out[s][b][a] = exp(x - m)
                   per vector: fmsub, add, 2 sub, 5 FMA, shift = 10 port-0/1 uops
                   -> peak 5 cycles/vector. 7 chains (2 registers each), constants from memory,
                   2^n bits computed right after nf and kept in out until e replaces them.
                   No bin-to-bin dependence, so it walks each bin row left to right.
  k3  normalise    out[s][b][a] *= 1 / sum_b out[s][b][a]
                   per vector: 1 FMA (sum, as s += e * 1.0) + 1 vmulps, both port 0/1; 2 loads, 1 store
                   + 1/sum per column (vrcpps + 1 Newton step: 3 uops per 16 vectors)
                   -> peak 1.09 cycles/vector on ports 0/1; loads and the store port need 1.0.
                   Software-pipelined: the 6 sums of unit u+1 are issued together with the
                   6 scales of unit u, with the scale 3 rows behind to hide 1/sum's latency.

  exp(t), t = (x - m) log2(e) <= 0:  nf = t + S (S = 1.5*2^23 rounds t to n, bits(nf) = 0x4B400000 + n),
     n = nf - S, f = t - n, 2^f ~ c0 + f(c1 + f(c2 + f(c3 + f(c4 + f c5)))),
     e = int add(bits(p), max(bits(nf), 0x4B400000 - 125) << 23).   Valid for |x - m| < 2.9e6.
*/

#define LD(p)    _mm256_load_ps(p)
#define ST(p, v) _mm256_store_ps((p), (v))
#define AI       static inline __attribute__((always_inline))
#define B8(v) {v, v, v, v, v, v, v, v}
static const float KX[8][8] __attribute__((aligned(32))) = {
  B8(1.4426950408889634f),      //0 log2(e)
  B8(12582912.0f),              //1 S = 1.5 * 2^23
  B8(0.0013266970636323094f),   //2 c5
  B8(0.009675459936261177f),    //3 c4
  B8(0.05550742521882057f),     //4 c3
  B8(0.24022121727466583f),     //5 c2
  B8(0.6931469440460205f),      //6 c1
  B8(1.0000001192092896f),      //7 c0
};
static const int KXB[8] __attribute__((aligned(32))) = B8(0x4B400000 - 125);
#undef B8

/* ===================================== k1: max ===================================== */
/* 3 x 8 kernel: 3 groups of 8 anchors = 24 max values, 3 vmaxps chains down the 16 bins.
   vmaxps: latency 3, 1 per cycle (port 1 only) -> exactly 3 independent chains keep port 1 busy
   every cycle. The 15 bin steps are fully unrolled; each step is 1 pointer add + 3 vmaxps with
   the load folded in (4 fused uops per 3 cycles; 1 load per cycle of 2), so port 1 is the only
   limit: 1 cycle per vector. The next unit's chains are independent, so units overlap.         */
AI void max_3x8(const float* x, const long A, float* ml)
{
  __m256 m0 = LD(x), m1 = LD(x + 8), m2 = LD(x + 16);
  const float* xb = x;
#pragma GCC unroll 15
  for (int b = 1; b < 16; ++b) {
    xb += A;
    __asm__("" : "+r"(xb));                     //walk the rows: no precomputed row addresses
    m0 = _mm256_max_ps(m0, LD(xb));
    m1 = _mm256_max_ps(m1, LD(xb + 8));
    m2 = _mm256_max_ps(m2, LD(xb + 16));
  }
  const __m256 L = _mm256_set1_ps(1.4426950408889634f);
  ST(ml,      _mm256_mul_ps(m0, L));
  ST(ml + 8,  _mm256_mul_ps(m1, L));
  ST(ml + 16, _mm256_mul_ps(m2, L));
}
/* tail: 1 or 2 groups */
AI void max_tail(const int G, const float* x, const long A, float* ml)
{
  __m256 m[2];
  for (int g = 0; g < G; ++g) m[g] = LD(x + 8 * g);
  for (int b = 1; b < 16; ++b)
    for (int g = 0; g < G; ++g) m[g] = _mm256_max_ps(m[g], LD(x + (long)b * A + 8 * g));
  for (int g = 0; g < G; ++g) ST(ml + 8 * g, _mm256_mul_ps(m[g], _mm256_set1_ps(1.4426950408889634f)));
}

void softmax_k1_max(int sides, int A, const float* restrict in, float* restrict ml)
{
  for (int s = 0; s < sides; ++s) {
    const float* x = in + (long)s * 16 * A;
    float*       o = ml + (long)s * A;
    int a = 0;
    for (; a + 24 <= A; a += 24) max_3x8(x + a, A, o + a);
    if (A - a == 16) max_tail(2, x + a, A, o + a);
    else if (A - a == 8) max_tail(1, x + a, A, o + a);
  }
}

/* ===================================== k2: exp ===================================== */
/* G independent exps: x[0 .. 8G) of one bin row, ml for the same anchors -> e into y */
AI void exp_group(const int G, const float* xb, const float* ml, float* yb)
{
  __m256 f[8], p[8];
  const float* k = &KX[0][0];
  const int* kb = KXB;
  __asm__ __volatile__("" : "+r"(k), "+r"(kb));      //constants stay in memory, read once per use
  const __m256 L = LD(k), S = LD(k + 8);
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) f[g] = _mm256_fmsub_ps(LD(xb + 8 * g), L, LD(ml + 8 * g));   //t
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) p[g] = _mm256_add_ps(f[g], S);                               //nf
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) {                     //2^n bits -> y; clamp read from memory each time
    __m256i nb;                                     //(a register for it would push one chain to the stack)
    __asm__("vpmaxsd %1, %2, %0" : "=x"(nb) : "m"(*(const __m256i*)kb), "x"(_mm256_castps_si256(p[g])));
    _mm256_store_si256((__m256i*)(yb + 8 * g), _mm256_slli_epi32(nb, 23));
  }
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) p[g] = _mm256_sub_ps(p[g], S);                               //n
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) f[g] = _mm256_sub_ps(f[g], p[g]);                            //f
  { const __m256 c5 = LD(k + 16), c4 = LD(k + 24);
#pragma GCC unroll 8
    for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(c5, f[g], c4); }
#pragma GCC unroll 4
  for (int j = 4; j <= 7; ++j) {
    const __m256 c = LD(k + 8 * j);
#pragma GCC unroll 8
    for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], c);
  }
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) {        //e = bits(p) + stored 2^n bits; asm keeps the operand in memory
    __m256i e;
    __asm__ __volatile__("vpaddd %1, %2, %0" : "=x"(e) : "m"(*(const __m256i*)(yb + 8 * g)),
                         "x"(_mm256_castps_si256(p[g])));
    _mm256_store_si256((__m256i*)(yb + 8 * g), e);
  }
}

void softmax_k2_exp(int sides, int A, const float* restrict in, const float* restrict ml, float* restrict out)
{
  for (int s = 0; s < sides; ++s) {
    const float* mls = ml + (long)s * A;
    for (int b = 0; b < 16; ++b) {
      const float* xb = in  + ((long)s * 16 + b) * A;
      float*       yb = out + ((long)s * 16 + b) * A;
      int a = 0;
      for (; a + 56 <= A; a += 56) exp_group(7, xb + a, mls + a, yb + a);
      switch ((A - a) / 8) {                           //tail: the remaining 1 .. 6 groups together
        case 6: exp_group(6, xb + a, mls + a, yb + a); break;
        case 5: exp_group(5, xb + a, mls + a, yb + a); break;
        case 4: exp_group(4, xb + a, mls + a, yb + a); break;
        case 3: exp_group(3, xb + a, mls + a, yb + a); break;
        case 2: exp_group(2, xb + a, mls + a, yb + a); break;
        case 1: exp_group(1, xb + a, mls + a, yb + a); break;
      }
    }
  }
}

/* ===================================== k3: normalise ===================================== */
/* Per vector: 1 add (sum) + 1 mul (scale) + 2 loads + 1 store, + 1/sum per column.
   - The sum is an FMA, s += e * 1.0: vaddps runs on port 1 only, and Broadwell binds vmulps to
     port 0 or 1 when it enters the scheduler, so with vaddps port 1 would get ~1.5x its share.
     With FMA all 12 FP uops of a row are free to use either port: 6 cycles per row of 6 vectors.
   - 1/sum: vrcpps + one Newton step (3 uops, ~3e-7 error) instead of vdivps (~10 cycles each on
     Broadwell's divider).
   - Software pipeline over units of 6 groups (48 anchors), across side boundaries:
         iteration u:  K rows   sum(u+1)                 <- hides the latency of r(u) = 1/s(u)
                       16-K rows sum(u+1) + scale(u)      <- both ports busy
                       K rows   scale(u)                  <- overlaps the next iteration's first K rows
                       r(u+1) = 1/s(u+1)
     Registers: 6 sums + 6 reciprocals + 1.0 + 2.0 + 1 product = 15 of 16.                       */
#define K3_SKEW 3
AI __m256 recip(__m256 s)
{
  const __m256 r0 = _mm256_rcp_ps(s);
  return _mm256_mul_ps(r0, _mm256_fnmadd_ps(s, r0, _mm256_set1_ps(2.0f)));
}
/* walks the units (48 anchors) of all sides in order without dividing: an integer division per unit
   (u / ups, u % ups) costs ~25 cycles on Broadwell, on the path of every load and store of the unit */
typedef struct { float* p; int i; } walker;
AI void step(walker* w, const long A, const int ups)
{
  w->p += 48;
  if (++w->i == ups) { w->i = 0; w->p += 16 * A - 48 * (long)ups; }
}
/* simple path for 1 group (tail columns): sum, 1/sum, scale */
AI void norm_group(float* y, const long A)
{
  __m256 s = LD(y);
  for (int b = 1; b < 16; ++b) s = _mm256_add_ps(s, LD(y + (long)b * A));
  const __m256 r = recip(s);
  for (int b = 0; b < 16; ++b) ST(y + (long)b * A, _mm256_mul_ps(LD(y + (long)b * A), r));
}

void softmax_k3_norm(int sides, int A, float* restrict out)
{
  const int ups = A / 48, units = sides * ups;
  const __m256 one = _mm256_set1_ps(1.0f);
  if (units > 0) {
    __m256 s[6], r[6];
    walker wn = {out, 0}, ws = {out, 0};                    //sum stream, scale stream
    { const float* yn = wn.p;                                //prologue: sum of unit 0
#pragma GCC unroll 6
      for (int g = 0; g < 6; ++g) s[g] = LD(yn + 8 * g);
#pragma GCC unroll 1
      for (int b = 1; b < 16; ++b) {
        yn += A; __asm__("" : "+r"(yn));
#pragma GCC unroll 6
        for (int g = 0; g < 6; ++g) s[g] = _mm256_fmadd_ps(LD(yn + 8 * g), one, s[g]);
      }
#pragma GCC unroll 6
      for (int g = 0; g < 6; ++g) r[g] = recip(s[g]);
    }
    for (int u = 0; u + 1 < units; ++u) {                  //one unit = straight-line code, 16 + K rows
      step(&wn, A, ups);
      const float* yn = wn.p;                               //sum stream:   unit u+1
      float*       ys = ws.p;                               //scale stream: unit u
      step(&ws, A, ups);
#pragma GCC unroll 6
      for (int g = 0; g < 6; ++g) s[g] = LD(yn + 8 * g);   //sum row 0
#pragma GCC unroll 18
      for (int b = 1; b < 16 + K3_SKEW; ++b) {
        if (b < 16) yn += A;
        __asm__("" : "+r"(yn), "+r"(ys));
#pragma GCC unroll 6
        for (int g = 0; g < 6; ++g) {
          if (b < 16) s[g] = _mm256_fmadd_ps(LD(yn + 8 * g), one, s[g]);
          if (b >= K3_SKEW) ST(ys + 8 * g, _mm256_mul_ps(LD(ys + 8 * g), r[g]));
        }
        if (b >= K3_SKEW) ys += A;
      }
#pragma GCC unroll 6
      for (int g = 0; g < 6; ++g) r[g] = recip(s[g]);
    }
    { float* ys = ws.p;                                      //epilogue: scale of the last unit
#pragma GCC unroll 1
      for (int b = 0; b < 16; ++b) {
        __asm__("" : "+r"(ys));
#pragma GCC unroll 6
        for (int g = 0; g < 6; ++g) ST(ys + 8 * g, _mm256_mul_ps(LD(ys + 8 * g), r[g]));
        ys += A;
      }
    }
  }
  for (int sd = 0; sd < sides; ++sd)                        //tail columns (A % 48)
    for (int a = 48 * ups; a < A; a += 8) norm_group(out + (long)sd * 16 * A + a, A);
}

/* ===================================== diagnostics (timing only) =====================================
   k3 split into its two halves, same 6-group units and pointer walking, no software pipeline:
     scale only : y = e * r with r fixed (1 vmulps + 1 store per vector)        -> limit 1 cycle (store port)
     sum only   : 6 FMA sums per row, 1/sum, result written once per column     -> limit ~0.5 cycle (2 loads/cycle)
   They do not produce a softmax.                                                                        */
void diag_k3_scale(int sides, int A, float* restrict out)
{
  __m256 r[6];
  for (int g = 0; g < 6; ++g) r[g] = _mm256_set1_ps(1.0f + 1e-7f * g);
  const int ups = A / 48;
  walker w = {out, 0};
  for (int u = 0; u < sides * ups; ++u, step(&w, A, ups)) {
    float* ys = w.p;
#pragma GCC unroll 1
    for (int b = 0; b < 16; ++b) {
      __asm__("" : "+r"(ys));
#pragma GCC unroll 6
      for (int g = 0; g < 6; ++g) ST(ys + 8 * g, _mm256_mul_ps(LD(ys + 8 * g), r[g]));
      ys += A;
    }
    for (int g = 0; g < 6; ++g) __asm__("" : "+x"(r[g]));   //r stays in registers, not constant-folded
  }
}
void diag_k3_sum(int sides, int A, float* restrict out)
{
  const __m256 one = _mm256_set1_ps(1.0f);
  const int ups = A / 48;
  walker w = {out, 0};
  for (int u = 0; u < sides * ups; ++u, step(&w, A, ups)) {
    float* yn = w.p;
    float* y0 = yn;
    __m256 s[6];
#pragma GCC unroll 6
    for (int g = 0; g < 6; ++g) s[g] = LD(yn + 8 * g);
#pragma GCC unroll 1
    for (int b = 1; b < 16; ++b) {
      yn += A; __asm__("" : "+r"(yn));
#pragma GCC unroll 6
      for (int g = 0; g < 6; ++g) s[g] = _mm256_fmadd_ps(LD(yn + 8 * g), one, s[g]);
    }
#pragma GCC unroll 6
    for (int g = 0; g < 6; ++g) __asm__ __volatile__("" :: "x"(recip(s[g])));   //keep the work
    (void)y0;
  }
}

/* sum + reciprocal, G columns wide: r[s][a] = 1 / sum_b out[s][b][a]  (diagnostic for k3's first half)
   Per vector: 1 load + 1 FMA (s += e * 1.0); per column of 16: vrcpps + Newton (3 port-0/1 uops).
   Both FMA ports busy needs latency 5 x 2/cycle = 10 chains in flight. Registers: G sums + 1.0 + 2.0
   + 1 temporary for the reciprocal -> G <= 13; G = 12 (96 anchors).
   Limit: (1 + 3/16) port-0/1 uops / 2 ports = 0.59 cycle/vector (loads: 0.5).                       */
AI void sumrcp_unit(const int G, const float* y, const long A, float* r)
{
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 s[12];
#pragma GCC unroll 12
  for (int g = 0; g < G; ++g) s[g] = LD(y + 8 * g);
  const float* yb = y;
#pragma GCC unroll 15
  for (int b = 1; b < 16; ++b) {
    yb += A;
    __asm__("" : "+r"(yb));
#pragma GCC unroll 12
    for (int g = 0; g < G; ++g) s[g] = _mm256_fmadd_ps(LD(yb + 8 * g), one, s[g]);
  }
#pragma GCC unroll 12
  for (int g = 0; g < G; ++g) ST(r + 8 * g, recip(s[g]));
}
void diag_k3_sumrcp(int sides, int A, const float* restrict out, float* restrict r)
{
  for (int sd = 0; sd < sides; ++sd) {
    const float* y = out + (long)sd * 16 * A;
    float*       o = r + (long)sd * A;
    int a = 0;
    for (; a + 96 <= A; a += 96) sumrcp_unit(12, y + a, A, o + a);
    for (; a + 48 <= A; a += 48) sumrcp_unit(6, y + a, A, o + a);
    for (; a < A; a += 8) sumrcp_unit(1, y + a, A, o + a);
  }
}


/* ============================ variant B: the subtract moves from k2 to k1 ============================
  k1b  max + subtract   out[s][b][a] = t = x * log2(e) - m * log2(e)
                        3 x 8 kernel: 3 vmaxps chains down the 16 bins, then a second sweep of the
                        same 16 rows: load x, 1 fmsub, store t.
                        per vector: vmaxps (port 1) + fmsub (port 0/1), 2 loads, 1 store
                        -> peak 1 cycle/vector (store port; ports 0/1 and loads also need 1.0)
  k2b  exp of t         in place on out: per vector add, 2 sub, 5 FMA, shift = 9 port-0/1 uops,
                        1 load -> peak 4.5 cycles/vector. Chain 5 cycles shorter than k2.       */
AI void maxsub_3x8(const float* x, const long A, float* y)
{
  __m256 m0 = LD(x), m1 = LD(x + 8), m2 = LD(x + 16);
  const float* xb = x;
#pragma GCC unroll 15
  for (int b = 1; b < 16; ++b) {
    xb += A;
    __asm__("" : "+r"(xb));
    m0 = _mm256_max_ps(m0, LD(xb));
    m1 = _mm256_max_ps(m1, LD(xb + 8));
    m2 = _mm256_max_ps(m2, LD(xb + 16));
  }
  const __m256 L = _mm256_set1_ps(1.4426950408889634f);
  m0 = _mm256_mul_ps(m0, L); m1 = _mm256_mul_ps(m1, L); m2 = _mm256_mul_ps(m2, L);
  xb = x;
  float* yb = y;
#pragma GCC unroll 16
  for (int b = 0; b < 16; ++b) {
    __asm__("" : "+r"(xb), "+r"(yb));
    ST(yb,      _mm256_fmsub_ps(LD(xb),      L, m0));
    ST(yb + 8,  _mm256_fmsub_ps(LD(xb + 8),  L, m1));
    ST(yb + 16, _mm256_fmsub_ps(LD(xb + 16), L, m2));
    xb += A; yb += A;
  }
}
AI void maxsub_tail(const int G, const float* x, const long A, float* y)
{
  const __m256 L = _mm256_set1_ps(1.4426950408889634f);
  __m256 m[2];
  for (int g = 0; g < G; ++g) m[g] = LD(x + 8 * g);
  for (int b = 1; b < 16; ++b)
    for (int g = 0; g < G; ++g) m[g] = _mm256_max_ps(m[g], LD(x + (long)b * A + 8 * g));
  for (int g = 0; g < G; ++g) m[g] = _mm256_mul_ps(m[g], L);
  for (int b = 0; b < 16; ++b)
    for (int g = 0; g < G; ++g)
      ST(y + (long)b * A + 8 * g, _mm256_fmsub_ps(LD(x + (long)b * A + 8 * g), L, m[g]));
}
void softmax_k1b_maxsub(int sides, int A, const float* restrict in, float* restrict out)
{
  for (int s = 0; s < sides; ++s) {
    const float* x = in  + (long)s * 16 * A;
    float*       y = out + (long)s * 16 * A;
    int a = 0;
    for (; a + 24 <= A; a += 24) maxsub_3x8(x + a, A, y + a);
    if (A - a == 16) maxsub_tail(2, x + a, A, y + a);
    else if (A - a == 8) maxsub_tail(1, x + a, A, y + a);
  }
}

/* G independent exps of t, in place: y[0 .. 8G) of one bin row */
AI void expt_group(const int G, float* yb)
{
  __m256 f[8], p[8];
  const float* k = &KX[0][0];
  const int* kb = KXB;
  __asm__ __volatile__("" : "+r"(k), "+r"(kb));
  const __m256 S = LD(k + 8);
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) f[g] = LD(yb + 8 * g);                                      //t
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) p[g] = _mm256_add_ps(f[g], S);                               //nf
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) {                     //2^n bits -> y (t is already in f)
    __m256i nb;
    __asm__("vpmaxsd %1, %2, %0" : "=x"(nb) : "m"(*(const __m256i*)kb), "x"(_mm256_castps_si256(p[g])));
    _mm256_store_si256((__m256i*)(yb + 8 * g), _mm256_slli_epi32(nb, 23));
  }
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) p[g] = _mm256_sub_ps(p[g], S);                               //n
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) f[g] = _mm256_sub_ps(f[g], p[g]);                            //f
  { const __m256 c5 = LD(k + 16), c4 = LD(k + 24);
#pragma GCC unroll 8
    for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(c5, f[g], c4); }
#pragma GCC unroll 4
  for (int j = 4; j <= 7; ++j) {
    const __m256 c = LD(k + 8 * j);
#pragma GCC unroll 8
    for (int g = 0; g < G; ++g) p[g] = _mm256_fmadd_ps(p[g], f[g], c);
  }
#pragma GCC unroll 8
  for (int g = 0; g < G; ++g) {
    __m256i e;
    __asm__ __volatile__("vpaddd %1, %2, %0" : "=x"(e) : "m"(*(const __m256i*)(yb + 8 * g)),
                         "x"(_mm256_castps_si256(p[g])));
    _mm256_store_si256((__m256i*)(yb + 8 * g), e);
  }
}
void softmax_k2b_exp_t(int sides, int A, float* restrict out)
{
  const long rows = (long)sides * 16;
  for (long r = 0; r < rows; ++r) {
    float* yb = out + r * A;
    int a = 0;
    for (; a + 56 <= A; a += 56) expt_group(7, yb + a);
    switch ((A - a) / 8) {
      case 6: expt_group(6, yb + a); break;
      case 5: expt_group(5, yb + a); break;
      case 4: expt_group(4, yb + a); break;
      case 3: expt_group(3, yb + a); break;
      case 2: expt_group(2, yb + a); break;
      case 1: expt_group(1, yb + a); break;
    }
  }
}