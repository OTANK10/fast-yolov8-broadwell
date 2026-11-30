#include <immintrin.h>

/*
  SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x)), 8 floats per ymm register.

  Math (per lane):
    1. t = -x * log2(e), clamped to [-126, 126]      exp(-x) = 2^t
    2. n = round(t),  f = t - n  (f in [-0.5, 0.5])   2^t = 2^n * 2^f
    3. 2^f ~ c0 + c1 f + c2 f^2 + c3 f^3 + c4 f^4 + c5 f^5   (Horner: 5 FMAs)
    4. 2^n  = float whose exponent bits are (n + 127)        ((n + 127) << 23)
    5. silu = x / (1 + 2^f * 2^n)                             (exact divide)

  Broadwell analysis, one vector:
    critical path  L = 3 mul + 3 max + 3 min + 6 round + 3 sub + 5x5 FMA + 3 mul + 3 add + 17 div
                     = 66 cycles
    throughput     T = 10 cycles  (vdivps ymm: one every ~10 cycles; divider-bound)
    in flight      L / T ~ 7 vectors -> provided by out-of-order execution + renaming,
                   because every vector is independent; ONE vector per iteration is enough.
    registers      11 constants + ~4 working values = 15 of 16 ymm -> no spills.
*/

static inline __m256 silu8(__m256 x)
{
  //constants (the compiler hoists these out of the loop: 11 ymm registers)
  const __m256  neg_log2e = _mm256_set1_ps(-1.4426950408889634f);
  const __m256  t_min     = _mm256_set1_ps(-126.0f);
  const __m256  t_max     = _mm256_set1_ps( 126.0f);
  const __m256i bias      = _mm256_set1_epi32(127);
  const __m256  c5        = _mm256_set1_ps(0.0013266970636323094f);
  const __m256  c4        = _mm256_set1_ps(0.009675459936261177f);
  const __m256  c3        = _mm256_set1_ps(0.05550742521882057f);
  const __m256  c2        = _mm256_set1_ps(0.24022121727466583f);
  const __m256  c1        = _mm256_set1_ps(0.6931469440460205f);
  const __m256  c0        = _mm256_set1_ps(1.0000001192092896f);
  const __m256  one       = _mm256_set1_ps(1.0f);

  //1. t = -x * log2(e), clamped
  __m256 t = _mm256_mul_ps(x, neg_log2e);
  t = _mm256_max_ps(t, t_min);
  t = _mm256_min_ps(t, t_max);

  //2. integer part n and fraction f
  __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(t, n);

  //3. 2^f by Horner's rule
  __m256 p = c5;
  p = _mm256_fmadd_ps(p, f, c4);
  p = _mm256_fmadd_ps(p, f, c3);
  p = _mm256_fmadd_ps(p, f, c2);
  p = _mm256_fmadd_ps(p, f, c1);
  p = _mm256_fmadd_ps(p, f, c0);

  //4. 2^n from the exponent bits
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), bias), 23);

  //5. x / (1 + 2^f * 2^n)
  __m256 d = _mm256_add_ps(one, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
  return _mm256_div_ps(x, d);
}

void kernel
(
 int             n,
 float* restrict in,
 float* restrict out
 ){
  //this kernel supports n % 8 == 0, 32-byte aligned buffers
  if (n % 8 != 0) return;

  //one vector per iteration: vectors are independent, so the out-of-order core
  //overlaps ~7 iterations by itself (L / T = 66 / 10)
  for (int i = 0; i < n; i += 8) {
    __m256 x = _mm256_load_ps(&in[i]);
    _mm256_store_ps(&out[i], silu8(x));
  }
}


/*
  Variant B: Estrin's scheme for the polynomial (same 5 operations, depth 3 instead of 5).
    q0 = c0 + c1 f,  q1 = c2 + c3 f,  q2 = c4 + c5 f,  f2 = f*f      (all in parallel)
    p  = q0 + f2 * (q1 + f2 * q2)
  critical path: 3 mul + 3 max + 3 min + 6 round + 3 sub + 15 (3 FMA levels) + 3 mul + 3 add + 17 div
               = 56 cycles (-10)
*/
static inline __m256 silu8_estrin(__m256 x)
{
  const __m256  neg_log2e = _mm256_set1_ps(-1.4426950408889634f);
  const __m256  t_min     = _mm256_set1_ps(-126.0f);
  const __m256  t_max     = _mm256_set1_ps( 126.0f);
  const __m256i bias      = _mm256_set1_epi32(127);
  const __m256  c5        = _mm256_set1_ps(0.0013266970636323094f);
  const __m256  c4        = _mm256_set1_ps(0.009675459936261177f);
  const __m256  c3        = _mm256_set1_ps(0.05550742521882057f);
  const __m256  c2        = _mm256_set1_ps(0.24022121727466583f);
  const __m256  c1        = _mm256_set1_ps(0.6931469440460205f);
  const __m256  c0        = _mm256_set1_ps(1.0000001192092896f);
  const __m256  one       = _mm256_set1_ps(1.0f);

  __m256 t = _mm256_mul_ps(x, neg_log2e);
  t = _mm256_max_ps(t, t_min);
  t = _mm256_min_ps(t, t_max);
  __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(t, n);

  //3. 2^f by Estrin's scheme
  __m256 f2 = _mm256_mul_ps(f, f);
  __m256 q0 = _mm256_fmadd_ps(c1, f, c0);
  __m256 q1 = _mm256_fmadd_ps(c3, f, c2);
  __m256 q2 = _mm256_fmadd_ps(c5, f, c4);
  __m256 r  = _mm256_fmadd_ps(q2, f2, q1);
  __m256 p  = _mm256_fmadd_ps(r, f2, q0);

  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), bias), 23);
  __m256 d = _mm256_add_ps(one, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
  return _mm256_div_ps(x, d);
}

/*
  Variant C: Estrin + clamp moved OFF the critical path.
  The clamp only exists to keep the exponent bits (n + 127) in range; f = t - round(t)
  is fine for any t. So clamp the INTEGER n on the 2^n side path (vpmaxsd/vpminsd, 1 cycle,
  ports 1/5) instead of clamping t in float on the main path (vmaxps/vminps, 3 cycles each,
  port 1 only). For |t| > 126 the result is unchanged in practice: e^(-x) underflows to
  ~2^-126 (silu = x) or saturates at ~2^126 (silu ~ -1e-36).
  (YOLOv8n SiLU inputs on bus640 reach -121 .. +104, so a clamp IS needed.)
  critical path: 3 mul + 6 round + 3 sub + 15 + 3 mul + 3 add + 17 div = 50 cycles (-16)
*/
static inline __m256 silu8_estrin_iclamp(__m256 x)
{
  const __m256  neg_log2e = _mm256_set1_ps(-1.4426950408889634f);
  const __m256i n_min     = _mm256_set1_epi32(-126);
  const __m256i n_max     = _mm256_set1_epi32( 126);
  const __m256i bias      = _mm256_set1_epi32(127);
  const __m256  c5        = _mm256_set1_ps(0.0013266970636323094f);
  const __m256  c4        = _mm256_set1_ps(0.009675459936261177f);
  const __m256  c3        = _mm256_set1_ps(0.05550742521882057f);
  const __m256  c2        = _mm256_set1_ps(0.24022121727466583f);
  const __m256  c1        = _mm256_set1_ps(0.6931469440460205f);
  const __m256  c0        = _mm256_set1_ps(1.0000001192092896f);
  const __m256  one       = _mm256_set1_ps(1.0f);

  __m256 t = _mm256_mul_ps(x, neg_log2e);
  __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(t, n);

  __m256 f2 = _mm256_mul_ps(f, f);
  __m256 q0 = _mm256_fmadd_ps(c1, f, c0);
  __m256 q1 = _mm256_fmadd_ps(c3, f, c2);
  __m256 q2 = _mm256_fmadd_ps(c5, f, c4);
  __m256 r  = _mm256_fmadd_ps(q2, f2, q1);
  __m256 p  = _mm256_fmadd_ps(r, f2, q0);

  //side path: integer clamp, then exponent bits
  __m256i ni = _mm256_cvtps_epi32(n);
  ni = _mm256_min_epi32(_mm256_max_epi32(ni, n_min), n_max);
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(ni, bias), 23);

  __m256 d = _mm256_add_ps(one, _mm256_mul_ps(p, _mm256_castsi256_ps(e)));
  return _mm256_div_ps(x, d);
}

void kernel_estrin
(
 int             n,
 float* restrict in,
 float* restrict out
 ){
  if (n % 8 != 0) return;
  for (int i = 0; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_estrin(_mm256_load_ps(&in[i])));
}

void kernel_estrin_iclamp
(
 int             n,
 float* restrict in,
 float* restrict out
 ){
  if (n % 8 != 0) return;
  for (int i = 0; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_estrin_iclamp(_mm256_load_ps(&in[i])));
}

//divider probe: 12 independent chains of x <- 1.5 / x (values alternate, never
//denormal). Enough chains to keep the divider busy, so time / (12 * reps) =
//cycles per vdivps ymm (the throughput T_div).
void probe_div
(
 int             reps,
 float* restrict v
 ){
  const __m256 num = _mm256_set1_ps(1.5f);
  //every chain starts from a different value, otherwise the compiler merges
  //identical chains into one (it did: 12 chains became 1)
  const __m256 x = _mm256_load_ps(v);
  __m256 a0  = x,                                        a1  = _mm256_add_ps(x, _mm256_set1_ps(0.01f));
  __m256 a2  = _mm256_add_ps(x, _mm256_set1_ps(0.02f)),  a3  = _mm256_add_ps(x, _mm256_set1_ps(0.03f));
  __m256 a4  = _mm256_add_ps(x, _mm256_set1_ps(0.04f)),  a5  = _mm256_add_ps(x, _mm256_set1_ps(0.05f));
  __m256 a6  = _mm256_add_ps(x, _mm256_set1_ps(0.06f)),  a7  = _mm256_add_ps(x, _mm256_set1_ps(0.07f));
  __m256 a8  = _mm256_add_ps(x, _mm256_set1_ps(0.08f)),  a9  = _mm256_add_ps(x, _mm256_set1_ps(0.09f));
  __m256 a10 = _mm256_add_ps(x, _mm256_set1_ps(0.10f)),  a11 = _mm256_add_ps(x, _mm256_set1_ps(0.11f));
  for (int r = 0; r < reps; ++r) {
    a0 = _mm256_div_ps(num, a0);   a1 = _mm256_div_ps(num, a1);   a2 = _mm256_div_ps(num, a2);
    a3 = _mm256_div_ps(num, a3);   a4 = _mm256_div_ps(num, a4);   a5 = _mm256_div_ps(num, a5);
    a6 = _mm256_div_ps(num, a6);   a7 = _mm256_div_ps(num, a7);   a8 = _mm256_div_ps(num, a8);
    a9 = _mm256_div_ps(num, a9);   a10 = _mm256_div_ps(num, a10); a11 = _mm256_div_ps(num, a11);
  }
  __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
             _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
  s = _mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(a8, a9), _mm256_add_ps(a10, a11)));
  _mm256_store_ps(v, s);
}

//latency probes: `reps` SiLUs where each one waits for the previous result.
//x <- silu(x) + 0.25 stays near its fixed point (~0.81), so values never
//decay toward denormals. Each step = SiLU latency + 3 cycles (vaddps).
#define CHAIN(NAME, F)                                          \
void NAME(int reps, float* restrict v)                          \
{                                                               \
  const __m256 quarter = _mm256_set1_ps(0.25f);                 \
  __m256 x = _mm256_load_ps(v);                                 \
  for (int r = 0; r < reps; ++r)                                \
    x = _mm256_add_ps(F(x), quarter);                           \
  _mm256_store_ps(v, x);                                        \
}
CHAIN(kernel_chain, silu8)
CHAIN(kernel_chain_estrin, silu8_estrin)
CHAIN(kernel_chain_estrin_iclamp, silu8_estrin_iclamp)


/*
  Variant H (Horner, constants in MEMORY, k vectors explicitly in flight).

  Same math as `kernel` (Horner, float clamp). The difference is where the 11
  constants live:
    `kernel`  : 11 constants held in ymm registers  -> 11 + 3 working = 14 of 16,
                room for only ONE vector of working values in the source.
    variant H : constants read from L1 as memory operands of each instruction
                (vmulps/vmaxps/vminps/vfmadd213ps/vpaddd ymm, ymm, [mem]).
                AVX2 has no float immediates and no embedded broadcast, so each
                constant is stored as a full 32-byte vector (8 copies).
                Registers: 3 working per vector -> k = 1, 2, 4 vectors fit (3k <= 16).
  Cost: one extra L1 load per constant use (~11 per vector); Broadwell has 2 load
  ports and this loop otherwise uses ~1 load per vector, so the loads are nearly free.

  The empty asm on the pointer makes it opaque to the compiler, so it cannot hoist
  the loads out of the loop back into registers (it would, otherwise).
*/
#define B8(v) {v, v, v, v, v, v, v, v}
static const float KF[10][8] __attribute__((aligned(32))) = {
  B8(-1.4426950408889634f),   //0 -log2(e)
  B8(-126.0f),                //1 clamp low
  B8( 126.0f),                //2 clamp high
  B8(0.0013266970636323094f), //3 c5
  B8(0.009675459936261177f),  //4 c4
  B8(0.05550742521882057f),   //5 c3
  B8(0.24022121727466583f),   //6 c2
  B8(0.6931469440460205f),    //7 c1
  B8(1.0000001192092896f),    //8 c0
  B8(1.0f),                   //9 one
};
static const int KI[8] __attribute__((aligned(32))) = B8(127);   //exponent bias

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

//1 vector per iteration, constants from memory (isolates the effect of memory operands)
void kernel_mem1(int n, float* restrict in, float* restrict out)
{
  if (n % 8 != 0) return;
  for (int i = 0; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));
}

//2 independent vectors per iteration, written out explicitly
void kernel_mem2(int n, float* restrict in, float* restrict out)
{
  if (n % 8 != 0) return;
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    __m256 y0 = silu8_mem(_mm256_load_ps(&in[i    ]), &KF[0][0], KI);
    __m256 y1 = silu8_mem(_mm256_load_ps(&in[i + 8]), &KF[0][0], KI);
    _mm256_store_ps(&out[i    ], y0);
    _mm256_store_ps(&out[i + 8], y1);
  }
  for (; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));
}

//4 independent vectors per iteration, written out explicitly (3 x 4 = 12 working ymm)
void kernel_mem4(int n, float* restrict in, float* restrict out)
{
  if (n % 8 != 0) return;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    __m256 y0 = silu8_mem(_mm256_load_ps(&in[i     ]), &KF[0][0], KI);
    __m256 y1 = silu8_mem(_mm256_load_ps(&in[i +  8]), &KF[0][0], KI);
    __m256 y2 = silu8_mem(_mm256_load_ps(&in[i + 16]), &KF[0][0], KI);
    __m256 y3 = silu8_mem(_mm256_load_ps(&in[i + 24]), &KF[0][0], KI);
    _mm256_store_ps(&out[i     ], y0);
    _mm256_store_ps(&out[i +  8], y1);
    _mm256_store_ps(&out[i + 16], y2);
    _mm256_store_ps(&out[i + 24], y3);
  }
  for (; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));
}

/*
  Same as kernel_mem4, but written INTERLEAVED: every step is applied to all 4
  vectors before the next step, so 4 independent chains sit side by side in the
  instruction stream (kernel_mem4 writes the 4 chains one after another and
  leaves the overlap to the out-of-order core).
*/
void kernel_mem4i(int n, float* restrict in, float* restrict out)
{
  if (n % 8 != 0) return;
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    const float* k = &KF[0][0];
    const int*  ki = KI;
    __asm__("" : "+r"(k), "+r"(ki));
    #define KV(j) _mm256_load_ps(k + 8 * (j))
    #define FOR4(stmt) { int j; j = 0; stmt; j = 1; stmt; j = 2; stmt; j = 3; stmt; }
    __m256 x[4], t[4], n_[4], f[4], p[4];
    __m256i e[4];
    FOR4(x[j]  = _mm256_load_ps(&in[i + 8 * j]));
    FOR4(t[j]  = _mm256_mul_ps(x[j], KV(0)));
    FOR4(t[j]  = _mm256_max_ps(t[j], KV(1)));
    FOR4(t[j]  = _mm256_min_ps(t[j], KV(2)));
    FOR4(n_[j] = _mm256_round_ps(t[j], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    FOR4(f[j]  = _mm256_sub_ps(t[j], n_[j]));
    FOR4(p[j]  = _mm256_fmadd_ps(KV(3), f[j], KV(4)));
    FOR4(p[j]  = _mm256_fmadd_ps(p[j], f[j], KV(5)));
    FOR4(p[j]  = _mm256_fmadd_ps(p[j], f[j], KV(6)));
    FOR4(p[j]  = _mm256_fmadd_ps(p[j], f[j], KV(7)));
    FOR4(p[j]  = _mm256_fmadd_ps(p[j], f[j], KV(8)));
    FOR4(e[j]  = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n_[j]),
                                   _mm256_load_si256((const __m256i*)ki)), 23));
    FOR4(p[j]  = _mm256_fmadd_ps(p[j], _mm256_castsi256_ps(e[j]), KV(9)));
    FOR4(_mm256_store_ps(&out[i + 8 * j], _mm256_div_ps(_mm256_load_ps(&in[i + 8 * j]), p[j])));
    #undef FOR4
    #undef KV
  }
  for (; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));
}

/*
  Generic interleaved Horner: K vectors per iteration, each step applied to all K
  vectors before the next step. Constants are loaded once per iteration from memory
  and shared by the K vectors. ICLAMP selects the clamp:
    0 = float clamp of t on the main chain (vmaxps/vminps)
    1 = integer clamp of n on the 2^n side path (vpmaxsd/vpminsd)
    2 = NO clamp: only for measuring what the clamp costs. WRONG for |x| > ~87
        (the exponent bits wrap), so it fails the extreme-value check on purpose.
  ICLAMP = 1 moves the clamp off the main chain:
  f comes from the unclamped t, and the integer n is clamped on the 2^n side path
  (vpmaxsd/vpminsd), which shortens the critical path by the two float clamps.
  Working registers: ~3 per vector + 1 shared constant -> K = 5 is the limit
  (5 x 3 = 15, + 1 for the constant being shared = 16).
*/
static const int KI_LO[8] __attribute__((aligned(32))) = B8(-126);
static const int KI_HI[8] __attribute__((aligned(32))) = B8( 126);

#define SILU_INTERLEAVED(NAME, K, ICLAMP)                                              \
void NAME(int n, float* restrict in, float* restrict out)                              \
{                                                                                      \
  if (n % 8 != 0) return;                                                              \
  int i = 0;                                                                           \
  for (; i + 8 * (K) <= n; i += 8 * (K)) {                                             \
    const float* k = &KF[0][0];                                                        \
    const int*  ki = KI;                                                               \
    const int*  lo = KI_LO;                                                            \
    const int*  hi = KI_HI;                                                            \
    __asm__("" : "+r"(k), "+r"(ki), "+r"(lo), "+r"(hi));                               \
    __m256 t[K], nn[K], f[K], p[K];                                                    \
    __m256i e[K];                                                                      \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                \
      t[j] = _mm256_mul_ps(_mm256_load_ps(&in[i + 8 * j]), _mm256_load_ps(k));         \
    if ((ICLAMP) == 0) {                                                               \
      _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                              \
        t[j] = _mm256_max_ps(t[j], _mm256_load_ps(k + 8));                             \
      _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                              \
        t[j] = _mm256_min_ps(t[j], _mm256_load_ps(k + 16));                            \
    }                                                                                  \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                \
      nn[j] = _mm256_round_ps(t[j], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);    \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                \
      f[j] = _mm256_sub_ps(t[j], nn[j]);                                               \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                \
      p[j] = _mm256_fmadd_ps(_mm256_load_ps(k + 24), f[j], _mm256_load_ps(k + 32));    \
    _Pragma("GCC unroll 8") for (int c = 5; c <= 8; ++c)                               \
      _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                              \
        p[j] = _mm256_fmadd_ps(p[j], f[j], _mm256_load_ps(k + 8 * c));                 \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j) {                              \
      e[j] = _mm256_cvtps_epi32(nn[j]);                                                \
      if ((ICLAMP) == 1)                                                               \
        e[j] = _mm256_min_epi32(_mm256_max_epi32(e[j],                                 \
                 _mm256_load_si256((const __m256i*)lo)),                               \
                 _mm256_load_si256((const __m256i*)hi));                               \
      e[j] = _mm256_slli_epi32(_mm256_add_epi32(e[j],                                  \
               _mm256_load_si256((const __m256i*)ki)), 23);                            \
    }                                                                                  \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                \
      p[j] = _mm256_fmadd_ps(p[j], _mm256_castsi256_ps(e[j]), _mm256_load_ps(k + 72)); \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                \
      _mm256_store_ps(&out[i + 8 * j],                                                 \
                      _mm256_div_ps(_mm256_load_ps(&in[i + 8 * j]), p[j]));            \
  }                                                                                    \
  for (; i < n; i += 8)                                                                \
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));        \
}

SILU_INTERLEAVED(kernel_i2,    2, 0)   //2 interleaved, float clamp
SILU_INTERLEAVED(kernel_i3,    3, 0)   //3 interleaved, float clamp
SILU_INTERLEAVED(kernel_i4,    4, 0)   //4 interleaved, float clamp (same as kernel_mem4i)
SILU_INTERLEAVED(kernel_i4_ic, 4, 1)   //4 interleaved, integer clamp off the main chain
SILU_INTERLEAVED(kernel_i5,    5, 0)   //5 interleaved, float clamp
SILU_INTERLEAVED(kernel_i5_ic, 5, 1)   //5 interleaved, integer clamp
SILU_INTERLEAVED(kernel_i5_nc, 5, 2)   //5 interleaved, NO clamp (cost reference only; wrong for |x| > 87)

/*
  Horner + integer clamp, ONE vector per iteration, all constants held in
  registers (the compiler hoists the 11 broadcasts out of the loop: 11 + 3 = 14 ymm).
  Same math as kernel_i5_ic, but without interleaving or memory-operand constants,
  so the two isolate the effect of "5 chains + constants from memory".
*/
static inline __m256 silu8_ic(__m256 x)
{
  const __m256  neg_log2e = _mm256_set1_ps(-1.4426950408889634f);
  const __m256i n_min     = _mm256_set1_epi32(-126);
  const __m256i n_max     = _mm256_set1_epi32( 126);
  const __m256i bias      = _mm256_set1_epi32(127);
  const __m256  c5        = _mm256_set1_ps(0.0013266970636323094f);
  const __m256  c4        = _mm256_set1_ps(0.009675459936261177f);
  const __m256  c3        = _mm256_set1_ps(0.05550742521882057f);
  const __m256  c2        = _mm256_set1_ps(0.24022121727466583f);
  const __m256  c1        = _mm256_set1_ps(0.6931469440460205f);
  const __m256  c0        = _mm256_set1_ps(1.0000001192092896f);
  const __m256  one       = _mm256_set1_ps(1.0f);

  __m256 t = _mm256_mul_ps(x, neg_log2e);
  __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(t, n);
  __m256 p = c5;
  p = _mm256_fmadd_ps(p, f, c4);
  p = _mm256_fmadd_ps(p, f, c3);
  p = _mm256_fmadd_ps(p, f, c2);
  p = _mm256_fmadd_ps(p, f, c1);
  p = _mm256_fmadd_ps(p, f, c0);
  __m256i ni = _mm256_cvtps_epi32(n);
  ni = _mm256_min_epi32(_mm256_max_epi32(ni, n_min), n_max);
  __m256i e = _mm256_slli_epi32(_mm256_add_epi32(ni, bias), 23);
  __m256 d = _mm256_fmadd_ps(p, _mm256_castsi256_ps(e), one);
  return _mm256_div_ps(x, d);
}

void kernel_h1_ic(int n, float* restrict in, float* restrict out)
{
  if (n % 8 != 0) return;
  for (int i = 0; i < n; i += 8)
    _mm256_store_ps(&out[i], silu8_ic(_mm256_load_ps(&in[i])));
}


/*
  More chains: same math as kernel_i5_ic (integer clamp, Horner, vdivps), but each chain's 2^n bits
  are stored to out[] as soon as they are made, and the last FMA (d = p * 2^n + 1) reads them back
  as its memory operand. A chain then holds 2 registers (t -> f, and p) instead of 3, so K = 6-7
  chains fit in 16 ymm. One chain is ~59 cycles long (mul 3, round 6, sub 3, Horner 25, FMA 5,
  divide 17); feeding the divider every ~10 cycles needs ~6 in flight.
  The final vdivps overwrites the 2^n bits in out[] with y.
*/
#define SILU_EM(NAME, K)                                                                     \
void NAME(int n, float* restrict in, float* restrict out)                                    \
{                                                                                            \
  if (n % 8 != 0) return;                                                                    \
  int i = 0;                                                                                 \
  for (; i + 8 * (K) <= n; i += 8 * (K)) {                                                   \
    const float* k = &KF[0][0];                                                              \
    const int*  ki = KI;                                                                     \
    const int*  lo = KI_LO;                                                                  \
    const int*  hi = KI_HI;                                                                  \
    __asm__("" : "+r"(k), "+r"(ki), "+r"(lo), "+r"(hi));                                     \
    __m256 f[K], p[K];                                                                       \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                      \
      f[j] = _mm256_mul_ps(_mm256_load_ps(&in[i + 8 * j]), _mm256_load_ps(k));     /*t*/     \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j) {                                    \
      const __m256 nn = _mm256_round_ps(f[j], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);\
      __m256i e = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(nn),                  \
                    _mm256_load_si256((const __m256i*)lo)), _mm256_load_si256((const __m256i*)hi)); \
      e = _mm256_slli_epi32(_mm256_add_epi32(e, _mm256_load_si256((const __m256i*)ki)), 23);  \
      _mm256_store_si256((__m256i*)&out[i + 8 * j], e);                    /*2^n -> out*/    \
      f[j] = _mm256_sub_ps(f[j], nn);                                      /*f = t - n*/     \
    }                                                                                        \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                      \
      p[j] = _mm256_fmadd_ps(_mm256_load_ps(k + 24), f[j], _mm256_load_ps(k + 32));          \
    _Pragma("GCC unroll 8") for (int c = 5; c <= 8; ++c)                                     \
      _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j)                                    \
        p[j] = _mm256_fmadd_ps(p[j], f[j], _mm256_load_ps(k + 8 * c));                       \
    const __m256 one = _mm256_load_ps(k + 72);                                               \
    _Pragma("GCC unroll 8") for (int j = 0; j < K; ++j) {                                    \
      __asm__ __volatile__("vfmadd132ps %1, %2, %0"           /* p = p * 2^n (memory) + 1 */ \
                           : "+x"(p[j]) : "m"(*(const __m256*)&out[i + 8 * j]), "x"(one));   \
      _mm256_store_ps(&out[i + 8 * j], _mm256_div_ps(_mm256_load_ps(&in[i + 8 * j]), p[j]));  \
    }                                                                                        \
  }                                                                                          \
  for (; i < n; i += 8)                                                                      \
    _mm256_store_ps(&out[i], silu8_mem(_mm256_load_ps(&in[i]), &KF[0][0], KI));              \
}

SILU_EM(kernel_i5_em, 5)   //5 chains, 2^n via out[]
SILU_EM(kernel_i6_em, 6)   //6 chains
SILU_EM(kernel_i7_em, 7)   //7 chains