#include <immintrin.h>

/*
  Softmax over 16 bins, fused (V2 W6).  Layout in/out [sides][16][A], A % 8 == 0.
    y[s][b][a] = exp(x[s][b][a] - m) / sum_b exp(x[s][b][a] - m),   m = max_b x[s][b][a]
  One ymm = one bin of 8 neighbouring anchors (8 independent softmaxes, no shuffles).
  Unit = 16 bins x 48 anchors (W6 = 6 groups of 8), three passes while the unit is in L1:
    pass 1  ml = max_b x * log2(e)          6 vmaxps chains down the 16 bins
    pass 2  y = exp(x - m)                   per bin row, 6 independent exps (V2 exp below);
                                             2^n bits are parked in y until e replaces them
    pass 3  s = sum_b y,  r = 1/s,  y *= r   6 running sums, 1 vdivps per group (per 128 outputs)

  V2 exp(t), t = x log2(e) - ml <= 0:  nf = t + S (S = 1.5*2^23 rounds t to n, bits(nf) = 0x4B400000 + n),
     n = nf - S, f = t - n, 2^f ~ c0 + f(c1 + f(c2 + f(c3 + f(c4 + f c5)))),
     e = int add(bits(p), max(bits(nf), 0x4B400000 - 125) << 23).   No vroundps, no vcvtps2dq.

  Port 0/1 uops per vector: max 1 | fmsub 1, add 1, 2 sub, 5 FMA, shift 1 | sum 1 | scale 1 = 13
     -> 6.5 cycles per vector.  FLOPs per element (FMA = 2, max not counted):
     fmsub 2, f = t - n 1, Horner 10, p * 2^n 1, sum 1, scale 1 = 16  -> peak 8 x 16 / 6.5 = 19.7 FLOPs/cycle.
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

/* pass 2: exp (V2) */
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

/* pass 1: G max chains down the 16 bins -> ml = max * log2(e) */
AI void max_pass(const int G, const float* x, const long A, float* ml)
{
  __m256 m[6];
#pragma GCC unroll 6
  for (int g = 0; g < G; ++g) m[g] = LD(x + 8 * g);
  for (int b = 1; b < 16; ++b)
#pragma GCC unroll 6
    for (int g = 0; g < G; ++g) m[g] = _mm256_max_ps(m[g], LD(x + b * A + 8 * g));
  const __m256 L = _mm256_set1_ps(1.4426950408889634f);
#pragma GCC unroll 6
  for (int g = 0; g < G; ++g) ST(ml + 8 * g, _mm256_mul_ps(m[g], L));
}

/* pass 3: G running sums down the 16 bins, r = 1/s, scale the 16 rows */
AI void norm_pass(const int G, float* y, const long A)
{
  __m256 s[6], r[6];
#pragma GCC unroll 6
  for (int g = 0; g < G; ++g) s[g] = LD(y + 8 * g);
  for (int b = 1; b < 16; ++b)
#pragma GCC unroll 6
    for (int g = 0; g < G; ++g) s[g] = _mm256_add_ps(s[g], LD(y + b * A + 8 * g));
#pragma GCC unroll 6
  for (int g = 0; g < G; ++g) r[g] = _mm256_div_ps(_mm256_set1_ps(1.0f), s[g]);
  for (int b = 0; b < 16; ++b)
#pragma GCC unroll 6
    for (int g = 0; g < G; ++g) ST(y + b * A + 8 * g, _mm256_mul_ps(LD(y + b * A + 8 * g), r[g]));
}

/* one unit: 16 bins x 8G anchors */
AI void unit(const int G, const float* x, float* y, const long A)
{
  float ml[48] __attribute__((aligned(32)));
  max_pass(G, x, A, ml);
  for (int b = 0; b < 16; ++b) exp_group(G, x + b * A, ml, y + b * A);
  __asm__ __volatile__("" ::: "memory");          //pass 3 reads the e that pass 2 stored
  norm_pass(G, y, A);
}

void softmax(int sides, int A, const float* restrict in, float* restrict out)
{
  for (int s = 0; s < sides; ++s) {
    const float* x = in  + (long)s * 16 * A;
    float*       y = out + (long)s * 16 * A;
    int a = 0;
    for (; a + 48 <= A; a += 48) unit(6, x + a, y + a, A);
    switch ((A - a) / 8) {                           //tail: the remaining 1 .. 5 groups together
      case 5: unit(5, x + a, y + a, A); break;
      case 4: unit(4, x + a, y + a, A); break;
      case 3: unit(3, x + a, y + a, A); break;
      case 2: unit(2, x + a, y + a, A); break;
      case 1: unit(1, x + a, y + a, A); break;
    }
  }
}
