/* Operational models of clang's AArch64 NEON builtins:
 * - loads and stores: vld1-4 and vst1-4, with the vld1/vst1 _x2-_x4 forms;
 * - lane gets and sets: vget(q)_lane and vset(q)_lane;
 * - min/max and bitwise select: vmax(q), vmin(q) and vbsl(q);
 * - reductions across the lanes: vaddv(q), vmaxv(q), vminv(q) and the
 *   widening vaddlv(q);
 * - pairwise sums: vpadd(q), vpaddl(q), vpadal(q) and vpaddd;
 * - conversions between float and integer lanes, vcvt(q) in each rounding
 *   mode, and rounding to integral float lanes, vrnd(q);
 * - table lookups: vtbl1-4, vqtbl1-4(q) and vqtbx1-4(q);
 * - widening: vmull, vmovl and vshll_n, which vmlal, vmlsl, the _high forms
 *   and vmovl_high are written around;
 * - shifts by an immediate: vshl(q)_n and vshr(q)_n;
 * - narrowing: vmovn, vqmovn, vqmovun, and vshrn_n with its rounding and
 *   saturating forms;
 * - lane-wise: vabs(q), vqabs(q), vabd(q), vqadd(q), vqsub(q), vceqz(q),
 *   vcgtz(q), vcltz(q) and vtst(q);
 * - extracts: vext(q).
 *
 * arm_neon.h lowers vld1q_u8, vst2_f32 and the rest to type-generic
 * __builtin_neon_* calls whose last argument is clang's NeonTypeFlags code:
 * bits 0-3 the element type, 0x10 unsigned, 0x20 a 128-bit (q) vector. The
 * frontend renames those calls to the __ESBMC_neon_* models below.
 *
 * For loads and stores, memory is accessed one lane at a time with the lane's
 * own type, so memory safety is checked per element as for memcpy, and a float
 * lane is copied as a float rather than byte by byte. LD1-4 and ST1-4 need no
 * alignment, so a lane at a misaligned offset, in a byte buffer, a packed
 * struct or a float array alike, is moved as a packed one-member struct, whose
 * access skips the alignment check but keeps the bounds checks. Registers are
 * accessed as whole vectors of that type. The moves are unrolled, not looped,
 * so they need no --unwind. */

#include <fenv.h>
#include <math.h>
#include <stdint.h>

typedef signed char __esbmc_neon_d __attribute__((vector_size(8)));
typedef signed char __esbmc_neon_q __attribute__((vector_size(16)));

#define __ESBMC_NEON_REP4(X, j) X(j) X((j) + 1) X((j) + 2) X((j) + 3)
#define __ESBMC_NEON_REP16(X, j)                                               \
  __ESBMC_NEON_REP4(X, j)                                                      \
  __ESBMC_NEON_REP4(X, (j) + 4)                                                \
  __ESBMC_NEON_REP4(X, (j) + 8) __ESBMC_NEON_REP4(X, (j) + 12)
#define __ESBMC_NEON_REP64(X)                                                  \
  __ESBMC_NEON_REP16(X, 0)                                                     \
  __ESBMC_NEON_REP16(X, 16)                                                    \
  __ESBMC_NEON_REP16(X, 32) __ESBMC_NEON_REP16(X, 48)

/* Register lanes come from, or go to, nvec vectors at reg: signed char
 * vectors when raw (a builtin's own vector arguments and results), otherwise
 * vectors of the lane type (the struct a multi-vector load writes). */
#define __ESBMC_NEON_REG_IN(k)                                                 \
  if (k < nvec)                                                                \
    t[k] = raw ? __builtin_bit_cast(V, ((Q *)reg)[k]) : ((V *)reg)[k];
#define __ESBMC_NEON_REG_OUT(k)                                                \
  if (k < nvec)                                                                \
  {                                                                            \
    if (raw)                                                                   \
      ((Q *)reg)[k] = __builtin_bit_cast(Q, t[k]);                             \
    else                                                                       \
      ((V *)reg)[k] = t[k];                                                    \
  }

/* Lane j % lanes of vector j / lanes sits in memory at j when contiguous and
 * at lane * nvec + vector when interleaved. */
#define __ESBMC_NEON_LANE(j)                                                   \
  if ((j) < nvec * lanes)                                                      \
  {                                                                            \
    v = (j) / lanes;                                                           \
    l = (j) % lanes;                                                           \
    i = interleaved ? l * nvec + v : (j);                                      \
    if (load)                                                                  \
      t[v][l] = um[i].x;                                                       \
    else                                                                       \
      um[i].x = t[v][l];                                                       \
  }

#define __ESBMC_NEON_MOVE_W(T, W)                                              \
  {                                                                            \
    typedef T V __attribute__((vector_size(W)));                               \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(T);                                                 \
    typedef struct __attribute__((packed))                                     \
    {                                                                          \
      T x;                                                                     \
    } U;                                                                       \
    U *um = mem;                                                               \
    V t[4];                                                                    \
    int v, l, i;                                                               \
    if (!load)                                                                 \
    {                                                                          \
      __ESBMC_NEON_REP4(__ESBMC_NEON_REG_IN, 0)                                \
    }                                                                          \
    __ESBMC_NEON_REP64(__ESBMC_NEON_LANE)                                      \
    if (load)                                                                  \
    {                                                                          \
      __ESBMC_NEON_REP4(__ESBMC_NEON_REG_OUT, 0)                               \
    }                                                                          \
  }

#define __ESBMC_NEON_MOVE(T)                                                   \
  {                                                                            \
    if (type & 0x20)                                                           \
      __ESBMC_NEON_MOVE_W(T, 16)                                               \
    else                                                                       \
      __ESBMC_NEON_MOVE_W(T, 8)                                                \
  }

/* Move nvec vectors between memory at mem and registers at reg. */
void __ESBMC_neon_move(
  void *mem,
  void *reg,
  int type,
  int nvec,
  int interleaved,
  int load,
  int raw)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10;
  switch (type & 0xf)
  {
  case 0: /* Int8 */
    if (is_unsigned)
      __ESBMC_NEON_MOVE(uint8_t)
    else
      __ESBMC_NEON_MOVE(int8_t)
    break;
  case 1: /* Int16 */
    if (is_unsigned)
      __ESBMC_NEON_MOVE(uint16_t)
    else
      __ESBMC_NEON_MOVE(int16_t)
    break;
  case 2: /* Int32 */
    if (is_unsigned)
      __ESBMC_NEON_MOVE(uint32_t)
    else
      __ESBMC_NEON_MOVE(int32_t)
    break;
  case 3: /* Int64 */
    if (is_unsigned)
      __ESBMC_NEON_MOVE(uint64_t)
    else
      __ESBMC_NEON_MOVE(int64_t)
    break;
  case 4:  /* Poly8 */
  case 12: /* MFloat8, which ESBMC reads as an 8-bit unsigned integer */
    __ESBMC_NEON_MOVE(uint8_t)
    break;
  case 5: /* Poly16 */
    __ESBMC_NEON_MOVE(uint16_t)
    break;
  case 6: /* Poly64 */
    __ESBMC_NEON_MOVE(uint64_t)
    break;
/* Debian's clang disables SSE2, and so _Float16, on 32-bit x86. */
#ifdef __FLT16_MAX__
  case 8: /* Float16 */
    __ESBMC_NEON_MOVE(_Float16)
    break;
#endif
  case 9: /* Float32 */
    __ESBMC_NEON_MOVE(float)
    break;
  case 10: /* Float64 */
    __ESBMC_NEON_MOVE(double)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

__esbmc_neon_d __ESBMC_neon_vld1_v(const void *p, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_d r;
  __ESBMC_neon_move((void *)p, &r, type, 1, 0, 1, 1);
  return r;
}

__esbmc_neon_q __ESBMC_neon_vld1q_v(const void *p, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_q r;
  __ESBMC_neon_move((void *)p, &r, type, 1, 0, 1, 1);
  return r;
}

/* The multi-vector loads write their result through the first argument. */
#define __ESBMC_NEON_LOAD(name, nvec, interleaved)                             \
  void __ESBMC_neon_##name(void *ret, const void *p, int type)                 \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    __ESBMC_neon_move((void *)p, ret, type, nvec, interleaved, 1, 0);          \
  }

__ESBMC_NEON_LOAD(vld1_x2_v, 2, 0)
__ESBMC_NEON_LOAD(vld1q_x2_v, 2, 0)
__ESBMC_NEON_LOAD(vld1_x3_v, 3, 0)
__ESBMC_NEON_LOAD(vld1q_x3_v, 3, 0)
__ESBMC_NEON_LOAD(vld1_x4_v, 4, 0)
__ESBMC_NEON_LOAD(vld1q_x4_v, 4, 0)
__ESBMC_NEON_LOAD(vld2_v, 2, 1)
__ESBMC_NEON_LOAD(vld2q_v, 2, 1)
__ESBMC_NEON_LOAD(vld3_v, 3, 1)
__ESBMC_NEON_LOAD(vld3q_v, 3, 1)
__ESBMC_NEON_LOAD(vld4_v, 4, 1)
__ESBMC_NEON_LOAD(vld4q_v, 4, 1)

#define __ESBMC_NEON_STORE1(name, V)                                           \
  void __ESBMC_neon_##name(void *p, V a, int type)                             \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    __ESBMC_neon_move(p, &a, type, 1, 0, 0, 1);                                \
  }
#define __ESBMC_NEON_STORE2(name, V, interleaved)                              \
  void __ESBMC_neon_##name(void *p, V a, V b, int type)                        \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V v[2] = {a, b};                                                           \
    __ESBMC_neon_move(p, v, type, 2, interleaved, 0, 1);                       \
  }
#define __ESBMC_NEON_STORE3(name, V, interleaved)                              \
  void __ESBMC_neon_##name(void *p, V a, V b, V c, int type)                   \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V v[3] = {a, b, c};                                                        \
    __ESBMC_neon_move(p, v, type, 3, interleaved, 0, 1);                       \
  }
#define __ESBMC_NEON_STORE4(name, V, interleaved)                              \
  void __ESBMC_neon_##name(void *p, V a, V b, V c, V d, int type)              \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V v[4] = {a, b, c, d};                                                     \
    __ESBMC_neon_move(p, v, type, 4, interleaved, 0, 1);                       \
  }

__ESBMC_NEON_STORE1(vst1_v, __esbmc_neon_d)
__ESBMC_NEON_STORE1(vst1q_v, __esbmc_neon_q)
__ESBMC_NEON_STORE2(vst1_x2_v, __esbmc_neon_d, 0)
__ESBMC_NEON_STORE2(vst1q_x2_v, __esbmc_neon_q, 0)
__ESBMC_NEON_STORE3(vst1_x3_v, __esbmc_neon_d, 0)
__ESBMC_NEON_STORE3(vst1q_x3_v, __esbmc_neon_q, 0)
__ESBMC_NEON_STORE4(vst1_x4_v, __esbmc_neon_d, 0)
__ESBMC_NEON_STORE4(vst1q_x4_v, __esbmc_neon_q, 0)
__ESBMC_NEON_STORE2(vst2_v, __esbmc_neon_d, 1)
__ESBMC_NEON_STORE2(vst2q_v, __esbmc_neon_q, 1)
__ESBMC_NEON_STORE3(vst3_v, __esbmc_neon_d, 1)
__ESBMC_NEON_STORE3(vst3q_v, __esbmc_neon_q, 1)
__ESBMC_NEON_STORE4(vst4_v, __esbmc_neon_d, 1)
__ESBMC_NEON_STORE4(vst4q_v, __esbmc_neon_q, 1)

/* vget_lane_u8, vsetq_lane_f32 and the rest lower to one builtin per lane
 * size, with the vector and the scalar typed as in clang's prototype. clang
 * has already checked that the lane is a constant in range. */
#define __ESBMC_NEON_LANE_GET_SET(q, t, R, T, W)                               \
  typedef T __esbmc_neon_##q##t __attribute__((vector_size(W)));               \
  R __ESBMC_neon_vget##q##_lane_##t(__esbmc_neon_##q##t v, int lane)           \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    return v[lane];                                                            \
  }                                                                            \
  __esbmc_neon_##q##t __ESBMC_neon_vset##q##_lane_##t(                         \
    T x, __esbmc_neon_##q##t v, int lane)                                      \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    v[lane] = x;                                                               \
    return v;                                                                  \
  }

__ESBMC_NEON_LANE_GET_SET(, i8, unsigned char, signed char, 8)
__ESBMC_NEON_LANE_GET_SET(q, i8, unsigned char, signed char, 16)
__ESBMC_NEON_LANE_GET_SET(, i16, unsigned short, short, 8)
__ESBMC_NEON_LANE_GET_SET(q, i16, unsigned short, short, 16)
__ESBMC_NEON_LANE_GET_SET(, i32, unsigned int, int, 8)
__ESBMC_NEON_LANE_GET_SET(q, i32, unsigned int, int, 16)
__ESBMC_NEON_LANE_GET_SET(, i64, uint64_t, int64_t, 8)
__ESBMC_NEON_LANE_GET_SET(q, i64, uint64_t, int64_t, 16)
__ESBMC_NEON_LANE_GET_SET(, f32, float, float, 8)
__ESBMC_NEON_LANE_GET_SET(q, f32, float, float, 16)
__ESBMC_NEON_LANE_GET_SET(, f64, double, double, 8)
__ESBMC_NEON_LANE_GET_SET(q, f64, double, double, 16)

/* Lane j of the result is the larger (max) or smaller lane j of x and y. A
 * float lane follows FMAX and FMIN: a NaN in either lane gives a NaN, and of
 * two equal lanes, which differ at most in the sign of zero, max takes the
 * one with a clear sign bit and min the one with a set sign bit. */
#define __ESBMC_NEON_INT_PICK(a, b, max)                                       \
  (((max) ? (a) > (b) : (a) < (b)) ? (a) : (b))
#define __ESBMC_NEON_FLOAT_PICK(a, b, max)                                     \
  ((a) != (a) || (b) != (b) ? ((a) != (a) ? (a) : (b))                         \
   : (a) == (b)             ? ((max) == !!__builtin_signbit(a) ? (b) : (a))    \
                            : __ESBMC_NEON_INT_PICK(a, b, max))
#define __ESBMC_NEON_MINMAX_LANE(j)                                            \
  if ((j) < lanes)                                                             \
    z[j] = __ESBMC_NEON_FLOAT_PICK(x[j], y[j], max);
#define __ESBMC_NEON_INT_MINMAX_LANE(j)                                        \
  if ((j) < lanes)                                                             \
    z[j] = __ESBMC_NEON_INT_PICK(x[j], y[j], max);

#define __ESBMC_NEON_MINMAX_W(T, W, LANE)                                      \
  {                                                                            \
    typedef T V __attribute__((vector_size(W)));                               \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(T);                                                 \
    V x = __builtin_bit_cast(V, *(Q *)a), y = __builtin_bit_cast(V, *(Q *)b);  \
    V z;                                                                       \
    __ESBMC_NEON_REP16(LANE, 0)                                                \
    *(Q *)r = __builtin_bit_cast(Q, z);                                        \
  }

#define __ESBMC_NEON_MINMAX(T, LANE)                                           \
  {                                                                            \
    if (type & 0x20)                                                           \
      __ESBMC_NEON_MINMAX_W(T, 16, LANE)                                       \
    else                                                                       \
      __ESBMC_NEON_MINMAX_W(T, 8, LANE)                                        \
  }

/* Write to r the lane-wise maximum, or minimum, of the vectors at a and b. */
void __ESBMC_neon_minmax(
  void *r,
  const void *a,
  const void *b,
  int type,
  int max)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10;
  switch (type & 0xf)
  {
  case 0: /* Int8 */
    if (is_unsigned)
      __ESBMC_NEON_MINMAX(uint8_t, __ESBMC_NEON_INT_MINMAX_LANE)
    else
      __ESBMC_NEON_MINMAX(int8_t, __ESBMC_NEON_INT_MINMAX_LANE)
    break;
  case 1: /* Int16 */
    if (is_unsigned)
      __ESBMC_NEON_MINMAX(uint16_t, __ESBMC_NEON_INT_MINMAX_LANE)
    else
      __ESBMC_NEON_MINMAX(int16_t, __ESBMC_NEON_INT_MINMAX_LANE)
    break;
  case 2: /* Int32 */
    if (is_unsigned)
      __ESBMC_NEON_MINMAX(uint32_t, __ESBMC_NEON_INT_MINMAX_LANE)
    else
      __ESBMC_NEON_MINMAX(int32_t, __ESBMC_NEON_INT_MINMAX_LANE)
    break;
  case 9: /* Float32 */
    __ESBMC_NEON_MINMAX(float, __ESBMC_NEON_MINMAX_LANE)
    break;
  case 10: /* Float64 */
    __ESBMC_NEON_MINMAX(double, __ESBMC_NEON_MINMAX_LANE)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

#define __ESBMC_NEON_MINMAX_FN(name, V, max)                                   \
  V __ESBMC_neon_##name(V a, V b, int type)                                    \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_minmax(&r, &a, &b, type, max);                                \
    return r;                                                                  \
  }

__ESBMC_NEON_MINMAX_FN(vmax_v, __esbmc_neon_d, 1)
__ESBMC_NEON_MINMAX_FN(vmaxq_v, __esbmc_neon_q, 1)
__ESBMC_NEON_MINMAX_FN(vmin_v, __esbmc_neon_d, 0)
__ESBMC_NEON_MINMAX_FN(vminq_v, __esbmc_neon_q, 0)

/* vaddvq_u8, vmaxv_s16 and the rest reduce the N lanes of a vector to one
 * scalar, combining them in order with __ESBMC_NEON_COMBINE: an integer sum
 * wraps to the lane width, and max and min pick as vmax and vmin do. The
 * scalar has type R, which is T except for the widening sums below. */
#define __ESBMC_NEON_ACROSS_LANE(j)                                            \
  if ((j) > 0 && (j) < lanes)                                                  \
    r = __ESBMC_NEON_COMBINE(r, v[j]);

#define __ESBMC_NEON_ACROSS_TO(name, T, R, N)                                  \
  typedef T __esbmc_neon_##name##_t                                            \
    __attribute__((vector_size(N * sizeof(T))));                               \
  R __ESBMC_neon_##name(__esbmc_neon_##name##_t v)                             \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    int lanes = N;                                                             \
    R r = v[0];                                                                \
    __ESBMC_NEON_REP16(__ESBMC_NEON_ACROSS_LANE, 0)                            \
    return r;                                                                  \
  }

#define __ESBMC_NEON_ACROSS(name, T, N) __ESBMC_NEON_ACROSS_TO(name, T, T, N)

#define __ESBMC_NEON_ACROSS_INT(op)                                            \
  __ESBMC_NEON_ACROSS(op##v_s8, int8_t, 8)                                     \
  __ESBMC_NEON_ACROSS(op##vq_s8, int8_t, 16)                                   \
  __ESBMC_NEON_ACROSS(op##v_u8, uint8_t, 8)                                    \
  __ESBMC_NEON_ACROSS(op##vq_u8, uint8_t, 16)                                  \
  __ESBMC_NEON_ACROSS(op##v_s16, int16_t, 4)                                   \
  __ESBMC_NEON_ACROSS(op##vq_s16, int16_t, 8)                                  \
  __ESBMC_NEON_ACROSS(op##v_u16, uint16_t, 4)                                  \
  __ESBMC_NEON_ACROSS(op##vq_u16, uint16_t, 8)                                 \
  __ESBMC_NEON_ACROSS(op##v_s32, int32_t, 2)                                   \
  __ESBMC_NEON_ACROSS(op##vq_s32, int32_t, 4)                                  \
  __ESBMC_NEON_ACROSS(op##v_u32, uint32_t, 2)                                  \
  __ESBMC_NEON_ACROSS(op##vq_u32, uint32_t, 4)

#define __ESBMC_NEON_ACROSS_FLOAT(op)                                          \
  __ESBMC_NEON_ACROSS(op##v_f32, float, 2)                                     \
  __ESBMC_NEON_ACROSS(op##vq_f32, float, 4)                                    \
  __ESBMC_NEON_ACROSS(op##vq_f64, double, 2)

#define __ESBMC_NEON_COMBINE(a, b) ((uint64_t)(a) + (uint64_t)(b))
__ESBMC_NEON_ACROSS_INT(vadd)
__ESBMC_NEON_ACROSS(vaddvq_s64, int64_t, 2)
__ESBMC_NEON_ACROSS(vaddvq_u64, uint64_t, 2)
__ESBMC_NEON_ACROSS(vpaddd_s64, int64_t, 2)
__ESBMC_NEON_ACROSS(vpaddd_u64, uint64_t, 2)
#undef __ESBMC_NEON_COMBINE

/* vaddlv(q) sums the lanes into a scalar twice the lane width. That holds the
 * sum of any 16 lanes, so unlike vaddv it never wraps. */
#define __ESBMC_NEON_COMBINE(a, b) ((a) + (b))
__ESBMC_NEON_ACROSS_TO(vaddlv_s8, int8_t, int16_t, 8)
__ESBMC_NEON_ACROSS_TO(vaddlvq_s8, int8_t, int16_t, 16)
__ESBMC_NEON_ACROSS_TO(vaddlv_u8, uint8_t, uint16_t, 8)
__ESBMC_NEON_ACROSS_TO(vaddlvq_u8, uint8_t, uint16_t, 16)
__ESBMC_NEON_ACROSS_TO(vaddlv_s16, int16_t, int32_t, 4)
__ESBMC_NEON_ACROSS_TO(vaddlvq_s16, int16_t, int32_t, 8)
__ESBMC_NEON_ACROSS_TO(vaddlv_u16, uint16_t, uint32_t, 4)
__ESBMC_NEON_ACROSS_TO(vaddlvq_u16, uint16_t, uint32_t, 8)
__ESBMC_NEON_ACROSS_TO(vaddlv_s32, int32_t, int64_t, 2)
__ESBMC_NEON_ACROSS_TO(vaddlvq_s32, int32_t, int64_t, 4)
__ESBMC_NEON_ACROSS_TO(vaddlv_u32, uint32_t, uint64_t, 2)
__ESBMC_NEON_ACROSS_TO(vaddlvq_u32, uint32_t, uint64_t, 4)
#undef __ESBMC_NEON_COMBINE

#define __ESBMC_NEON_COMBINE(a, b) __ESBMC_NEON_INT_PICK(a, b, 1)
__ESBMC_NEON_ACROSS_INT(vmax)
#undef __ESBMC_NEON_COMBINE
#define __ESBMC_NEON_COMBINE(a, b) __ESBMC_NEON_INT_PICK(a, b, 0)
__ESBMC_NEON_ACROSS_INT(vmin)
#undef __ESBMC_NEON_COMBINE
#define __ESBMC_NEON_COMBINE(a, b) __ESBMC_NEON_FLOAT_PICK(a, b, 1)
__ESBMC_NEON_ACROSS_FLOAT(vmax)
#undef __ESBMC_NEON_COMBINE
#define __ESBMC_NEON_COMBINE(a, b) __ESBMC_NEON_FLOAT_PICK(a, b, 0)
__ESBMC_NEON_ACROSS_FLOAT(vmin)
#undef __ESBMC_NEON_COMBINE

/* A float sum adds neighbouring lanes pairwise, as FADDP does, so rounding
 * follows (v0 + v1) + (v2 + v3). */
float __ESBMC_neon_vaddv_f32(__esbmc_neon_vmaxv_f32_t v)
{
__ESBMC_HIDE:;
  return v[0] + v[1];
}

float __ESBMC_neon_vaddvq_f32(__esbmc_neon_vmaxvq_f32_t v)
{
__ESBMC_HIDE:;
  return (v[0] + v[1]) + (v[2] + v[3]);
}

double __ESBMC_neon_vaddvq_f64(__esbmc_neon_vmaxvq_f64_t v)
{
__ESBMC_HIDE:;
  return v[0] + v[1];
}

double __ESBMC_neon_vpaddd_f64(__esbmc_neon_vmaxvq_f64_t v)
{
__ESBMC_HIDE:;
  return v[0] + v[1];
}

/* vpadd(a, b) puts the sums of neighbouring lanes of a, then of b, in the
 * lanes of the result, in the lane type: an integer sum wraps. vpaddl sums
 * each pair of lanes of a in the type twice as wide, which the NeonTypeFlags
 * code names, and vpadal adds those sums to the lanes of acc, wrapping. */
#define __ESBMC_NEON_PADD_LANE(j)                                              \
  if ((j) < lanes)                                                             \
  {                                                                            \
    int k = (j) < lanes / 2 ? 2 * (j) : 2 * (j) - lanes;                       \
    V s = (j) < lanes / 2 ? x : y;                                             \
    z[j] = __ESBMC_NEON_SUM(s[k], s[k + 1]);                                   \
  }

#define __ESBMC_NEON_PADD_W(T, U, W)                                           \
  {                                                                            \
    typedef U EU;                                                              \
    typedef T V __attribute__((vector_size(W)));                               \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(T);                                                 \
    V x = __builtin_bit_cast(V, *(Q *)a), y = __builtin_bit_cast(V, *(Q *)b);  \
    V z;                                                                       \
    __ESBMC_NEON_REP16(__ESBMC_NEON_PADD_LANE, 0)                              \
    *(Q *)r = __builtin_bit_cast(Q, z);                                        \
  }

#define __ESBMC_NEON_PADDL_LANE(j)                                             \
  if ((j) < lanes)                                                             \
    z[j] = (WU)(accumulate ? (WU)c[j] : 0) + (WU)(WT)x[2 * (j)] +              \
           (WU)(WT)x[2 * (j) + 1];

#define __ESBMC_NEON_PADDL_W(N, WS, WUS, W)                                    \
  {                                                                            \
    typedef WS WT;                                                             \
    typedef WUS WU;                                                            \
    typedef N VN __attribute__((vector_size(W)));                              \
    typedef WS VW __attribute__((vector_size(W)));                             \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(WS);                                                \
    VN x = __builtin_bit_cast(VN, *(Q *)a);                                    \
    VW c = __builtin_bit_cast(VW, *(Q *)acc);                                  \
    VW z;                                                                      \
    __ESBMC_NEON_REP4(__ESBMC_NEON_PADDL_LANE, 0)                              \
    __ESBMC_NEON_REP4(__ESBMC_NEON_PADDL_LANE, 4)                              \
    *(Q *)r = __builtin_bit_cast(Q, z);                                        \
  }

#define __ESBMC_NEON_PADD(S, U)                                                \
  {                                                                            \
    if (is_unsigned && q)                                                      \
      __ESBMC_NEON_PADD_W(U, U, 16)                                            \
    else if (is_unsigned)                                                      \
      __ESBMC_NEON_PADD_W(U, U, 8)                                             \
    else if (q)                                                                \
      __ESBMC_NEON_PADD_W(S, U, 16)                                            \
    else                                                                       \
      __ESBMC_NEON_PADD_W(S, U, 8)                                             \
  }

#define __ESBMC_NEON_PADDL(NS, NU, WS, WUS)                                    \
  {                                                                            \
    if (is_unsigned && q)                                                      \
      __ESBMC_NEON_PADDL_W(NU, WUS, WUS, 16)                                   \
    else if (is_unsigned)                                                      \
      __ESBMC_NEON_PADDL_W(NU, WUS, WUS, 8)                                    \
    else if (q)                                                                \
      __ESBMC_NEON_PADDL_W(NS, WS, WUS, 16)                                    \
    else                                                                       \
      __ESBMC_NEON_PADDL_W(NS, WS, WUS, 8)                                     \
  }

/* Write to r the pairwise sums of the vectors at a and b (vpadd) or, when
 * widen, those of the vector at a in the wide type, added to the vector at
 * acc when accumulate (vpaddl, vpadal). */
void __ESBMC_neon_pairwise(
  void *r,
  const void *acc,
  const void *a,
  const void *b,
  int type,
  int widen,
  int accumulate)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10, q = type & 0x20;
  if (widen)
  {
    switch (type & 0xf)
    {
    case 1: /* Int16 */
      __ESBMC_NEON_PADDL(int8_t, uint8_t, int16_t, uint16_t)
      break;
    case 2: /* Int32 */
      __ESBMC_NEON_PADDL(int16_t, uint16_t, int32_t, uint32_t)
      break;
    case 3: /* Int64 */
      __ESBMC_NEON_PADDL(int32_t, uint32_t, int64_t, uint64_t)
      break;
    default:
      __ESBMC_assert(0, "unsupported NEON element type");
    }
    return;
  }
#define __ESBMC_NEON_SUM(p, s) (EU)((EU)(p) + (EU)(s))
  switch (type & 0xf)
  {
  case 0: /* Int8 */
    __ESBMC_NEON_PADD(int8_t, uint8_t)
    break;
  case 1: /* Int16 */
    __ESBMC_NEON_PADD(int16_t, uint16_t)
    break;
  case 2: /* Int32 */
    __ESBMC_NEON_PADD(int32_t, uint32_t)
    break;
  case 3: /* Int64 */
    __ESBMC_NEON_PADD(int64_t, uint64_t)
    break;
#undef __ESBMC_NEON_SUM
#define __ESBMC_NEON_SUM(p, s) ((p) + (s))
  case 9: /* Float32 */
    __ESBMC_NEON_PADD(float, float)
    break;
  case 10: /* Float64 */
    __ESBMC_NEON_PADD(double, double)
    break;
#undef __ESBMC_NEON_SUM
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

#define __ESBMC_NEON_PADD_FN(name, V)                                          \
  V __ESBMC_neon_##name(V a, V b, int type)                                    \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_pairwise(&r, &a, &a, &b, type, 0, 0);                         \
    return r;                                                                  \
  }

#define __ESBMC_NEON_PADDL_FN(name, V)                                         \
  V __ESBMC_neon_##name(V a, int type)                                         \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_pairwise(&r, &a, &a, &a, type, 1, 0);                         \
    return r;                                                                  \
  }

#define __ESBMC_NEON_PADAL_FN(name, V)                                         \
  V __ESBMC_neon_##name(V acc, V a, int type)                                  \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_pairwise(&r, &acc, &a, &a, type, 1, 1);                       \
    return r;                                                                  \
  }

__ESBMC_NEON_PADD_FN(vpadd_v, __esbmc_neon_d)
__ESBMC_NEON_PADD_FN(vpaddq_v, __esbmc_neon_q)
__ESBMC_NEON_PADDL_FN(vpaddl_v, __esbmc_neon_d)
__ESBMC_NEON_PADDL_FN(vpaddlq_v, __esbmc_neon_q)
__ESBMC_NEON_PADAL_FN(vpadal_v, __esbmc_neon_d)
__ESBMC_NEON_PADAL_FN(vpadalq_v, __esbmc_neon_q)

/* vbslq_u8 and the rest pick each bit from a where the mask m is set and from
 * b where it is clear, whatever the element type. */
__esbmc_neon_d __ESBMC_neon_vbsl_v(
  __esbmc_neon_d m,
  __esbmc_neon_d a,
  __esbmc_neon_d b,
  int type)
{
__ESBMC_HIDE:;
  return (m & a) | (~m & b);
}

__esbmc_neon_q __ESBMC_neon_vbslq_v(
  __esbmc_neon_q m,
  __esbmc_neon_q a,
  __esbmc_neon_q b,
  int type)
{
__ESBMC_HIDE:;
  return (m & a) | (~m & b);
}

/* Carry-less product of two 8-bit polynomials, as PMULL computes it. */
uint16_t __ESBMC_neon_pmul8(uint8_t x, uint8_t y)
{
__ESBMC_HIDE:;
  uint16_t p = 0;
#define __ESBMC_NEON_PMUL_BIT(k)                                               \
  if (y & (1 << (k)))                                                          \
    p ^= (uint16_t)x << (k);
  __ESBMC_NEON_REP4(__ESBMC_NEON_PMUL_BIT, 0)
  __ESBMC_NEON_REP4(__ESBMC_NEON_PMUL_BIT, 4)
#undef __ESBMC_NEON_PMUL_BIT
  return p;
}

/* Lane j of the Q result is lane j of the D vector x widened and shifted
 * left, or multiplied by lane j of y, in the wide type, which cannot
 * overflow. */
#define __ESBMC_NEON_WIDEN_LANE(j)                                             \
  if ((j) < lanes)                                                             \
    z[j] = poly  ? __ESBMC_neon_pmul8(x[j], y[j])                              \
           : mul ? (WT)x[j] * (WT)y[j]                                         \
                 : (WT)x[j] * ((WT)1 << shift);

#define __ESBMC_NEON_WIDEN(N, W)                                               \
  {                                                                            \
    typedef N VN __attribute__((vector_size(8)));                              \
    typedef W WT;                                                              \
    typedef W VW __attribute__((vector_size(16)));                             \
    int lanes = 8 / sizeof(N);                                                 \
    VN x = __builtin_bit_cast(VN, *(__esbmc_neon_d *)a);                       \
    VN y = __builtin_bit_cast(VN, *(__esbmc_neon_d *)b);                       \
    VW z;                                                                      \
    __ESBMC_NEON_REP4(__ESBMC_NEON_WIDEN_LANE, 0)                              \
    __ESBMC_NEON_REP4(__ESBMC_NEON_WIDEN_LANE, 4)                              \
    *(__esbmc_neon_q *)r = __builtin_bit_cast(__esbmc_neon_q, z);              \
  }

/* Write to r the D vector at a widened and shifted left by shift, or its
 * product with the D vector at b. The NeonTypeFlags code names the wide
 * element type. */
void __ESBMC_neon_widen(
  void *r,
  const void *a,
  const void *b,
  int type,
  int mul,
  int shift)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10, poly = 0;
  switch (type & 0xf)
  {
  case 1: /* Int16 */
    if (is_unsigned)
      __ESBMC_NEON_WIDEN(uint8_t, uint16_t)
    else
      __ESBMC_NEON_WIDEN(int8_t, int16_t)
    break;
  case 2: /* Int32 */
    if (is_unsigned)
      __ESBMC_NEON_WIDEN(uint16_t, uint32_t)
    else
      __ESBMC_NEON_WIDEN(int16_t, int32_t)
    break;
  case 3: /* Int64 */
    if (is_unsigned)
      __ESBMC_NEON_WIDEN(uint32_t, uint64_t)
    else
      __ESBMC_NEON_WIDEN(int32_t, int64_t)
    break;
  case 5: /* Poly16, from vmull_p8 */
    poly = 1;
    __ESBMC_NEON_WIDEN(uint8_t, uint16_t)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

/* vmull_u8 and the rest; vmlal, vmlsl and the _high forms are vector
 * expressions around vmull in arm_neon.h, as vmovl_high is around vshll_n. */
__esbmc_neon_q
__ESBMC_neon_vmull_v(__esbmc_neon_d a, __esbmc_neon_d b, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_q r;
  __ESBMC_neon_widen(&r, &a, &b, type, 1, 0);
  return r;
}

__esbmc_neon_q __ESBMC_neon_vmovl_v(__esbmc_neon_d a, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_q r;
  __ESBMC_neon_widen(&r, &a, &a, type, 0, 0);
  return r;
}

__esbmc_neon_q __ESBMC_neon_vshll_n_v(__esbmc_neon_d a, int n, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_q r;
  __ESBMC_neon_widen(&r, &a, &a, type, 0, n);
  return r;
}

/* Lane j of the result is lane j of x shifted left by n, modulo the lane
 * width, or right by n: logically for an unsigned lane, arithmetically for a
 * signed one. clang has checked that n is from 0 to the width - 1 for a left
 * shift and from 1 to the width for a right one, which leaves 0 or the sign
 * bits. */
#define __ESBMC_NEON_SHIFT_LANE(j)                                             \
  if ((j) < lanes)                                                             \
    z[j] = !right        ? (ET)((uint64_t)(EU)x[j] << n)                       \
           : n < bits    ? (ET)(x[j] >> n)                                     \
           : is_unsigned ? (ET)0                                               \
                         : (ET)(x[j] >> (bits - 1));

#define __ESBMC_NEON_SHIFT_W(T, U, W)                                          \
  {                                                                            \
    typedef T ET;                                                              \
    typedef U EU;                                                              \
    typedef T V __attribute__((vector_size(W)));                               \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(T), bits = 8 * sizeof(T);                           \
    V x = __builtin_bit_cast(V, *(Q *)a);                                      \
    V z;                                                                       \
    __ESBMC_NEON_REP16(__ESBMC_NEON_SHIFT_LANE, 0)                             \
    *(Q *)r = __builtin_bit_cast(Q, z);                                        \
  }

#define __ESBMC_NEON_SHIFT(S, U)                                               \
  {                                                                            \
    if (is_unsigned)                                                           \
    {                                                                          \
      if (type & 0x20)                                                         \
        __ESBMC_NEON_SHIFT_W(U, U, 16)                                         \
      else                                                                     \
        __ESBMC_NEON_SHIFT_W(U, U, 8)                                          \
    }                                                                          \
    else if (type & 0x20)                                                      \
      __ESBMC_NEON_SHIFT_W(S, U, 16)                                           \
    else                                                                       \
      __ESBMC_NEON_SHIFT_W(S, U, 8)                                            \
  }

/* Write to r the vector at a with each lane shifted left, or right, by n. */
void __ESBMC_neon_shift(void *r, const void *a, int n, int type, int right)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10;
  switch (type & 0xf)
  {
  case 0: /* Int8 */
    __ESBMC_NEON_SHIFT(int8_t, uint8_t)
    break;
  case 1: /* Int16 */
    __ESBMC_NEON_SHIFT(int16_t, uint16_t)
    break;
  case 2: /* Int32 */
    __ESBMC_NEON_SHIFT(int32_t, uint32_t)
    break;
  case 3: /* Int64 */
    __ESBMC_NEON_SHIFT(int64_t, uint64_t)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

#define __ESBMC_NEON_SHIFT_FN(name, V, right)                                  \
  V __ESBMC_neon_##name(V a, int n, int type)                                  \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_shift(&r, &a, n, type, right);                                \
    return r;                                                                  \
  }

__ESBMC_NEON_SHIFT_FN(vshl_n_v, __esbmc_neon_d, 0)
__ESBMC_NEON_SHIFT_FN(vshlq_n_v, __esbmc_neon_q, 0)
__ESBMC_NEON_SHIFT_FN(vshr_n_v, __esbmc_neon_d, 1)
__ESBMC_NEON_SHIFT_FN(vshrq_n_v, __esbmc_neon_q, 1)

/* Lane-wise operations: lane j of the result comes from lane j of x (and y).
 * vabs wraps the most negative integer to itself and vqabs saturates it;
 * vabd is the exact difference modulo the lane width; vqadd and vqsub
 * saturate. vqdmulh is the high half of the doubled product, rounded to the
 * nearest with halves up for vqrdmulh, and saturates only when both lanes
 * are the most negative integer. A compare gives a lane of all ones or all
 * zeros of the lane's width; an absolute compare of a NaN is false. A float
 * vabs or vabd clears the sign bit, NaN included. */
enum
{
  __ESBMC_NEON_ABS,
  __ESBMC_NEON_QABS,
  __ESBMC_NEON_ABD,
  __ESBMC_NEON_QADD,
  __ESBMC_NEON_QSUB,
  __ESBMC_NEON_QDMULH,
  __ESBMC_NEON_QRDMULH,
  __ESBMC_NEON_CEQZ,
  __ESBMC_NEON_CGTZ,
  __ESBMC_NEON_CLTZ,
  __ESBMC_NEON_TST,
  __ESBMC_NEON_CAGT,
  __ESBMC_NEON_CAGE
};

#define __ESBMC_NEON_INT_LANEWISE_LANE(j)                                      \
  if ((j) < lanes)                                                             \
  {                                                                            \
    ET t = x[j] < 0 ? (ET)(0 - (EU)x[j]) : x[j];                               \
    switch (op)                                                                \
    {                                                                          \
    case __ESBMC_NEON_ABS:                                                     \
      z[j] = t;                                                                \
      break;                                                                   \
    case __ESBMC_NEON_QABS:                                                    \
      z[j] = t < 0 ? smax : t;                                                 \
      break;                                                                   \
    case __ESBMC_NEON_ABD:                                                     \
      z[j] = (ET)(x[j] > y[j] ? (EU)x[j] - (EU)y[j] : (EU)y[j] - (EU)x[j]);    \
      break;                                                                   \
    case __ESBMC_NEON_QADD:                                                    \
      if (__builtin_add_overflow(x[j], y[j], &t))                              \
        t = is_unsigned ? (ET)umax : x[j] < 0 ? smin : smax;                   \
      z[j] = t;                                                                \
      break;                                                                   \
    case __ESBMC_NEON_QSUB:                                                    \
      if (__builtin_sub_overflow(x[j], y[j], &t))                              \
        t = is_unsigned ? 0 : x[j] < 0 ? smin : smax;                          \
      z[j] = t;                                                                \
      break;                                                                   \
    case __ESBMC_NEON_QDMULH:                                                  \
    case __ESBMC_NEON_QRDMULH:                                                 \
    {                                                                          \
      int64_t h = (int64_t)x[j] * y[j];                                        \
      if (op == __ESBMC_NEON_QRDMULH)                                          \
        h += (int64_t)1 << (esize - 2);                                        \
      h >>= esize - 1;                                                         \
      z[j] = h > (int64_t)smax ? smax : (ET)h;                                 \
      break;                                                                   \
    }                                                                          \
    case __ESBMC_NEON_CEQZ:                                                    \
      m[j] = x[j] == 0 ? umax : 0;                                             \
      break;                                                                   \
    case __ESBMC_NEON_CGTZ:                                                    \
      m[j] = x[j] > 0 ? umax : 0;                                              \
      break;                                                                   \
    case __ESBMC_NEON_CLTZ:                                                    \
      m[j] = x[j] < 0 ? umax : 0;                                              \
      break;                                                                   \
    case __ESBMC_NEON_TST:                                                     \
      m[j] = (x[j] & y[j]) != 0 ? umax : 0;                                    \
      break;                                                                   \
    }                                                                          \
  }

#define __ESBMC_NEON_FLOAT_LANEWISE_LANE(j)                                    \
  if ((j) < lanes)                                                             \
  {                                                                            \
    ET d = op == __ESBMC_NEON_ABD ? x[j] - y[j] : x[j];                        \
    switch (op)                                                                \
    {                                                                          \
    case __ESBMC_NEON_ABS:                                                     \
    case __ESBMC_NEON_ABD:                                                     \
      z[j] =                                                                   \
        __builtin_bit_cast(ET, (EU)(__builtin_bit_cast(EU, d) & umax >> 1));   \
      break;                                                                   \
    case __ESBMC_NEON_CEQZ:                                                    \
      m[j] = x[j] == 0 ? umax : 0;                                             \
      break;                                                                   \
    case __ESBMC_NEON_CGTZ:                                                    \
      m[j] = x[j] > 0 ? umax : 0;                                              \
      break;                                                                   \
    case __ESBMC_NEON_CLTZ:                                                    \
      m[j] = x[j] < 0 ? umax : 0;                                              \
      break;                                                                   \
    case __ESBMC_NEON_CAGT:                                                    \
      m[j] = __builtin_fabs(x[j]) > __builtin_fabs(y[j]) ? umax : 0;           \
      break;                                                                   \
    case __ESBMC_NEON_CAGE:                                                    \
      m[j] = __builtin_fabs(x[j]) >= __builtin_fabs(y[j]) ? umax : 0;          \
      break;                                                                   \
    default:                                                                   \
      __ESBMC_assert(0, "unsupported NEON operation on float lanes");          \
    }                                                                          \
  }

/* T is the lane type and U the unsigned integer type of its width. */
#define __ESBMC_NEON_LANEWISE_W(T, U, W, LANE)                                 \
  {                                                                            \
    typedef T ET;                                                              \
    typedef U EU;                                                              \
    typedef T V __attribute__((vector_size(W)));                               \
    typedef U UV __attribute__((vector_size(W)));                              \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(T), esize = 8 * sizeof(T);                          \
    EU umax = ~(EU)0;                                                          \
    ET smax = (ET)(umax >> 1), smin = (ET)(umax - (umax >> 1));                \
    V x = __builtin_bit_cast(V, *(Q *)a), y = __builtin_bit_cast(V, *(Q *)b);  \
    V z;                                                                       \
    UV m;                                                                      \
    __ESBMC_NEON_REP16(LANE, 0)                                                \
    if (op >= __ESBMC_NEON_CEQZ)                                               \
      *(Q *)r = __builtin_bit_cast(Q, m);                                      \
    else                                                                       \
      *(Q *)r = __builtin_bit_cast(Q, z);                                      \
  }

#define __ESBMC_NEON_LANEWISE(T, U, LANE)                                      \
  {                                                                            \
    if (type & 0x20)                                                           \
      __ESBMC_NEON_LANEWISE_W(T, U, 16, LANE)                                  \
    else                                                                       \
      __ESBMC_NEON_LANEWISE_W(T, U, 8, LANE)                                   \
  }

#define __ESBMC_NEON_INT_LANEWISE(S, U)                                        \
  {                                                                            \
    if (is_unsigned)                                                           \
      __ESBMC_NEON_LANEWISE(U, U, __ESBMC_NEON_INT_LANEWISE_LANE)              \
    else                                                                       \
      __ESBMC_NEON_LANEWISE(S, U, __ESBMC_NEON_INT_LANEWISE_LANE)              \
  }

/* Write to r operation op on the vector at a, or on those at a and b, whose
 * lane type the NeonTypeFlags code names. */
void __ESBMC_neon_lanewise(
  void *r,
  const void *a,
  const void *b,
  int type,
  int op)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10;
  switch (type & 0xf)
  {
  case 4: /* Poly8 */
    is_unsigned = 1;
  case 0: /* Int8 */
    __ESBMC_NEON_INT_LANEWISE(int8_t, uint8_t)
    break;
  case 1: /* Int16 */
    __ESBMC_NEON_INT_LANEWISE(int16_t, uint16_t)
    break;
  case 2: /* Int32 */
    __ESBMC_NEON_INT_LANEWISE(int32_t, uint32_t)
    break;
  case 6: /* Poly64 */
    is_unsigned = 1;
  case 3: /* Int64 */
    __ESBMC_NEON_INT_LANEWISE(int64_t, uint64_t)
    break;
  case 9: /* Float32 */
    __ESBMC_NEON_LANEWISE(float, uint32_t, __ESBMC_NEON_FLOAT_LANEWISE_LANE)
    break;
  case 10: /* Float64 */
    __ESBMC_NEON_LANEWISE(double, uint64_t, __ESBMC_NEON_FLOAT_LANEWISE_LANE)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

#define __ESBMC_NEON_UNARY_FN(name, V, op)                                     \
  V __ESBMC_neon_##name(V a, int type)                                         \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_lanewise(&r, &a, &a, type, op);                               \
    return r;                                                                  \
  }

#define __ESBMC_NEON_BINARY_FN(name, V, op)                                    \
  V __ESBMC_neon_##name(V a, V b, int type)                                    \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_lanewise(&r, &a, &b, type, op);                               \
    return r;                                                                  \
  }

__ESBMC_NEON_UNARY_FN(vabs_v, __esbmc_neon_d, __ESBMC_NEON_ABS)
__ESBMC_NEON_UNARY_FN(vabsq_v, __esbmc_neon_q, __ESBMC_NEON_ABS)
__ESBMC_NEON_UNARY_FN(vqabs_v, __esbmc_neon_d, __ESBMC_NEON_QABS)
__ESBMC_NEON_UNARY_FN(vqabsq_v, __esbmc_neon_q, __ESBMC_NEON_QABS)
__ESBMC_NEON_BINARY_FN(vabd_v, __esbmc_neon_d, __ESBMC_NEON_ABD)
__ESBMC_NEON_BINARY_FN(vabdq_v, __esbmc_neon_q, __ESBMC_NEON_ABD)
__ESBMC_NEON_BINARY_FN(vqadd_v, __esbmc_neon_d, __ESBMC_NEON_QADD)
__ESBMC_NEON_BINARY_FN(vqaddq_v, __esbmc_neon_q, __ESBMC_NEON_QADD)
__ESBMC_NEON_BINARY_FN(vqsub_v, __esbmc_neon_d, __ESBMC_NEON_QSUB)
__ESBMC_NEON_BINARY_FN(vqsubq_v, __esbmc_neon_q, __ESBMC_NEON_QSUB)
__ESBMC_NEON_UNARY_FN(vceqz_v, __esbmc_neon_d, __ESBMC_NEON_CEQZ)
__ESBMC_NEON_UNARY_FN(vceqzq_v, __esbmc_neon_q, __ESBMC_NEON_CEQZ)
__ESBMC_NEON_UNARY_FN(vcgtz_v, __esbmc_neon_d, __ESBMC_NEON_CGTZ)
__ESBMC_NEON_UNARY_FN(vcgtzq_v, __esbmc_neon_q, __ESBMC_NEON_CGTZ)
__ESBMC_NEON_UNARY_FN(vcltz_v, __esbmc_neon_d, __ESBMC_NEON_CLTZ)
__ESBMC_NEON_UNARY_FN(vcltzq_v, __esbmc_neon_q, __ESBMC_NEON_CLTZ)
__ESBMC_NEON_BINARY_FN(vtst_v, __esbmc_neon_d, __ESBMC_NEON_TST)
__ESBMC_NEON_BINARY_FN(vtstq_v, __esbmc_neon_q, __ESBMC_NEON_TST)
__ESBMC_NEON_BINARY_FN(vqdmulh_v, __esbmc_neon_d, __ESBMC_NEON_QDMULH)
__ESBMC_NEON_BINARY_FN(vqdmulhq_v, __esbmc_neon_q, __ESBMC_NEON_QDMULH)
__ESBMC_NEON_BINARY_FN(vqrdmulh_v, __esbmc_neon_d, __ESBMC_NEON_QRDMULH)
__ESBMC_NEON_BINARY_FN(vqrdmulhq_v, __esbmc_neon_q, __ESBMC_NEON_QRDMULH)

/* The code of an absolute compare names the unsigned Int32 or Int64 mask;
 * the operands are the Float32 or Float64 lanes of the same width. vcalt and
 * vcale are vcagt and vcage with the operands swapped. */
#define __ESBMC_NEON_ABS_COMPARE_FN(name, V, op, swap)                         \
  V __ESBMC_neon_##name(V a, V b, int type)                                    \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    int ftype = (type & 0x20) | ((type & 0xf) == 2 ? 9 : 10);                  \
    if (swap)                                                                  \
      __ESBMC_neon_lanewise(&r, &b, &a, ftype, op);                            \
    else                                                                       \
      __ESBMC_neon_lanewise(&r, &a, &b, ftype, op);                            \
    return r;                                                                  \
  }

__ESBMC_NEON_ABS_COMPARE_FN(vcagt_v, __esbmc_neon_d, __ESBMC_NEON_CAGT, 0)
__ESBMC_NEON_ABS_COMPARE_FN(vcagtq_v, __esbmc_neon_q, __ESBMC_NEON_CAGT, 0)
__ESBMC_NEON_ABS_COMPARE_FN(vcage_v, __esbmc_neon_d, __ESBMC_NEON_CAGE, 0)
__ESBMC_NEON_ABS_COMPARE_FN(vcageq_v, __esbmc_neon_q, __ESBMC_NEON_CAGE, 0)
__ESBMC_NEON_ABS_COMPARE_FN(vcalt_v, __esbmc_neon_d, __ESBMC_NEON_CAGT, 1)
__ESBMC_NEON_ABS_COMPARE_FN(vcaltq_v, __esbmc_neon_q, __ESBMC_NEON_CAGT, 1)
__ESBMC_NEON_ABS_COMPARE_FN(vcale_v, __esbmc_neon_d, __ESBMC_NEON_CAGE, 1)
__ESBMC_NEON_ABS_COMPARE_FN(vcaleq_v, __esbmc_neon_q, __ESBMC_NEON_CAGE, 1)

/* Lane j of the result is a[j] + b[j] * c[j] rounded once. */
#define __ESBMC_NEON_FMA_LANE(j)                                               \
  if ((j) < lanes)                                                             \
    z[j] = sizeof(ET) == 4 ? fmaf(x[j], y[j], w[j]) : fma(x[j], y[j], w[j]);

#define __ESBMC_NEON_FMA_W(T, W)                                               \
  {                                                                            \
    typedef T ET;                                                              \
    typedef T V __attribute__((vector_size(W)));                               \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(T);                                                 \
    V w = __builtin_bit_cast(V, *(Q *)a), x = __builtin_bit_cast(V, *(Q *)b),  \
      y = __builtin_bit_cast(V, *(Q *)c), z;                                   \
    __ESBMC_NEON_REP4(__ESBMC_NEON_FMA_LANE, 0)                                \
    *(Q *)r = __builtin_bit_cast(Q, z);                                        \
  }

void __ESBMC_neon_fma(
  void *r,
  const void *a,
  const void *b,
  const void *c,
  int type)
{
__ESBMC_HIDE:;
  switch (type & 0x2f)
  {
  case 9: /* Float32 */
    __ESBMC_NEON_FMA_W(float, 8)
    break;
  case 10: /* Float64 */
    __ESBMC_NEON_FMA_W(double, 8)
    break;
  case 0x29:
    __ESBMC_NEON_FMA_W(float, 16)
    break;
  case 0x2a:
    __ESBMC_NEON_FMA_W(double, 16)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

#define __ESBMC_NEON_FMA_FN(name, V)                                           \
  V __ESBMC_neon_##name(V a, V b, V c, int type)                               \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_fma(&r, &a, &b, &c, type);                                    \
    return r;                                                                  \
  }

__ESBMC_NEON_FMA_FN(vfma_v, __esbmc_neon_d)
__ESBMC_NEON_FMA_FN(vfmaq_v, __esbmc_neon_q)

/* Lane j of the D result is lane j of the Q vector x shifted right by n,
 * rounded to the nearest with halves up when round (adding bit n - 1 of x,
 * which cannot overflow), then truncated to the narrow type or saturated to
 * it. Truncation keeps the low bits, as a conversion to the unsigned narrow
 * type does. */
#define __ESBMC_NEON_NARROW_LANE(j)                                            \
  if ((j) < lanes)                                                             \
  {                                                                            \
    W w = round ? (x[j] >> n) + ((x[j] >> (n - 1)) & 1) : x[j] >> n;           \
    z[j] = !saturate ? (N)(UN)w : w < lo ? (N)lo : w > hi ? (N)hi : (N)w;      \
  }

#define __ESBMC_NEON_NARROW(NT, UNT, WT)                                       \
  {                                                                            \
    typedef NT N;                                                              \
    typedef UNT UN;                                                            \
    typedef WT W;                                                              \
    typedef NT VN __attribute__((vector_size(8)));                             \
    typedef WT VW __attribute__((vector_size(16)));                            \
    int lanes = 8 / sizeof(NT);                                                \
    UN umax = ~(UN)0;                                                          \
    int is_signed = (N)umax < 0;                                               \
    W hi = is_signed ? (W)(umax >> 1) : (W)umax;                               \
    W lo = is_signed ? -hi - 1 : 0;                                            \
    VW x = __builtin_bit_cast(VW, *(__esbmc_neon_q *)a);                       \
    VN z;                                                                      \
    __ESBMC_NEON_REP4(__ESBMC_NEON_NARROW_LANE, 0)                             \
    __ESBMC_NEON_REP4(__ESBMC_NEON_NARROW_LANE, 4)                             \
    *(__esbmc_neon_d *)r = __builtin_bit_cast(__esbmc_neon_d, z);              \
  }

/* Write to r the Q vector at a narrowed after a right shift by n, rounded or
 * not: truncated, or saturated to the narrow type, which the NeonTypeFlags
 * code names. The wide lanes are signed when the narrow ones are, or when
 * from_signed. */
void __ESBMC_neon_narrow(
  void *r,
  const void *a,
  int type,
  int n,
  int saturate,
  int from_signed,
  int round)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10;
  switch (type & 0xf)
  {
  case 0: /* Int8 */
    if (!is_unsigned)
      __ESBMC_NEON_NARROW(int8_t, uint8_t, int16_t)
    else if (from_signed)
      __ESBMC_NEON_NARROW(uint8_t, uint8_t, int16_t)
    else
      __ESBMC_NEON_NARROW(uint8_t, uint8_t, uint16_t)
    break;
  case 1: /* Int16 */
    if (!is_unsigned)
      __ESBMC_NEON_NARROW(int16_t, uint16_t, int32_t)
    else if (from_signed)
      __ESBMC_NEON_NARROW(uint16_t, uint16_t, int32_t)
    else
      __ESBMC_NEON_NARROW(uint16_t, uint16_t, uint32_t)
    break;
  case 2: /* Int32 */
    if (!is_unsigned)
      __ESBMC_NEON_NARROW(int32_t, uint32_t, int64_t)
    else if (from_signed)
      __ESBMC_NEON_NARROW(uint32_t, uint32_t, int64_t)
    else
      __ESBMC_NEON_NARROW(uint32_t, uint32_t, uint64_t)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

__esbmc_neon_d __ESBMC_neon_vmovn_v(__esbmc_neon_q a, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_d r;
  __ESBMC_neon_narrow(&r, &a, type, 0, 0, 0, 0);
  return r;
}

__esbmc_neon_d __ESBMC_neon_vqmovn_v(__esbmc_neon_q a, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_d r;
  __ESBMC_neon_narrow(&r, &a, type, 0, 1, 0, 0);
  return r;
}

/* vqmovun_s16 and the rest saturate signed lanes to the unsigned type. */
__esbmc_neon_d __ESBMC_neon_vqmovun_v(__esbmc_neon_q a, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_d r;
  __ESBMC_neon_narrow(&r, &a, type, 0, 1, 1, 0);
  return r;
}

/* vshrn_n_s16 and the rest shift right by n from 1 to the narrow width; the
 * q forms saturate, the r forms round, and the un forms saturate a signed lane
 * to the unsigned type. */
#define __ESBMC_NEON_NARROW_N_FN(name, saturate, from_signed, round)           \
  __esbmc_neon_d __ESBMC_neon_##name(__esbmc_neon_q a, int n, int type)        \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    __esbmc_neon_d r;                                                          \
    __ESBMC_neon_narrow(&r, &a, type, n, saturate, from_signed, round);        \
    return r;                                                                  \
  }

__ESBMC_NEON_NARROW_N_FN(vshrn_n_v, 0, 0, 0)
__ESBMC_NEON_NARROW_N_FN(vrshrn_n_v, 0, 0, 1)
__ESBMC_NEON_NARROW_N_FN(vqshrn_n_v, 1, 0, 0)
__ESBMC_NEON_NARROW_N_FN(vqrshrn_n_v, 1, 0, 1)
__ESBMC_NEON_NARROW_N_FN(vqshrun_n_v, 1, 1, 0)
__ESBMC_NEON_NARROW_N_FN(vqrshrun_n_v, 1, 1, 1)

/* Rounding of a float or double lane to an integral value: toward zero, to
 * nearest with ties away from zero, down, to nearest with ties to even, up,
 * or in the current rounding mode. A float lane is rounded as a double, which
 * is exact. */
enum
{
  __ESBMC_NEON_RND_Z,
  __ESBMC_NEON_RND_A,
  __ESBMC_NEON_RND_M,
  __ESBMC_NEON_RND_N,
  __ESBMC_NEON_RND_P,
  __ESBMC_NEON_RND_I
};

double __ESBMC_neon_round(double x, int mode)
{
__ESBMC_HIDE:;
  switch (mode)
  {
  case __ESBMC_NEON_RND_Z:
    return trunc(x);
  case __ESBMC_NEON_RND_A:
    return round(x);
  case __ESBMC_NEON_RND_M:
    return floor(x);
  case __ESBMC_NEON_RND_P:
    return ceil(x);
  case __ESBMC_NEON_RND_N:
  {
    int save = fegetround();
    fesetround(FE_TONEAREST);
    double r = nearbyint(x);
    fesetround(save);
    return r;
  }
  default:
    return nearbyint(x);
  }
}

/* vcvtq_s32_f32 and the rest round each float lane in their mode and convert
 * it to the integer lane type, saturating, with a NaN giving 0. vcvtq_f32_s32
 * and the rest convert integer lanes to float lanes. vrndq_f32 and the rest
 * round float lanes to integral float lanes. The vcvt_n forms treat the
 * integer as fixed point with fbits fraction bits; scaling by a power of two
 * is exact, so the conversion still rounds once. */
enum
{
  __ESBMC_NEON_TO_INT,
  __ESBMC_NEON_TO_FLOAT,
  __ESBMC_NEON_TO_INTEGRAL
};

#define __ESBMC_NEON_CONVERT_LANE(j)                                           \
  if ((j) < lanes)                                                             \
  {                                                                            \
    if (kind == __ESBMC_NEON_TO_FLOAT)                                         \
      f[j] = (FT)i[j] / scale;                                                 \
    else                                                                       \
    {                                                                          \
      FT t = (FT)__ESBMC_neon_round(f[j] * scale, mode);                       \
      if (kind == __ESBMC_NEON_TO_INTEGRAL)                                    \
        f[j] = t;                                                              \
      else                                                                     \
        i[j] = t != t ? 0 : t >= hi ? imax : t < lo ? imin : (IT)t;            \
    }                                                                          \
  }

#define __ESBMC_NEON_CONVERT_W(F, I, U, W)                                     \
  {                                                                            \
    typedef F FT;                                                              \
    typedef I IT;                                                              \
    typedef F VF __attribute__((vector_size(W)));                              \
    typedef I VI __attribute__((vector_size(W)));                              \
    typedef signed char Q __attribute__((vector_size(W)));                     \
    int lanes = W / sizeof(F);                                                 \
    U umax = ~(U)0, half = umax - (umax >> 1);                                 \
    int is_signed = (I)umax < 0;                                               \
    IT imax = (I)(is_signed ? umax >> 1 : umax),                               \
       imin = is_signed ? (I)half : 0;                                         \
    FT hi = is_signed ? (F)half : 2 * (F)half, lo = is_signed ? -(F)half : 0;  \
    FT scale =                                                                 \
      (FT) __builtin_bit_cast(double, (uint64_t)(1023 + fbits) << 52);         \
    VF f = __builtin_bit_cast(VF, *(Q *)a);                                    \
    VI i = __builtin_bit_cast(VI, *(Q *)a);                                    \
    __ESBMC_NEON_REP4(__ESBMC_NEON_CONVERT_LANE, 0)                            \
    if (kind == __ESBMC_NEON_TO_INT)                                           \
      *(Q *)r = __builtin_bit_cast(Q, i);                                      \
    else                                                                       \
      *(Q *)r = __builtin_bit_cast(Q, f);                                      \
  }

#define __ESBMC_NEON_CONVERT(F, S, U)                                          \
  {                                                                            \
    if (is_unsigned && q)                                                      \
      __ESBMC_NEON_CONVERT_W(F, U, U, 16)                                      \
    else if (is_unsigned)                                                      \
      __ESBMC_NEON_CONVERT_W(F, U, U, 8)                                       \
    else if (q)                                                                \
      __ESBMC_NEON_CONVERT_W(F, S, U, 16)                                      \
    else                                                                       \
      __ESBMC_NEON_CONVERT_W(F, S, U, 8)                                       \
  }

/* Write to r the conversion of the vector at a. The NeonTypeFlags code names
 * the integer lane type, the result's or the source's, or the float lane type
 * when rounding to integral values. */
void __ESBMC_neon_convert(
  void *r,
  const void *a,
  int type,
  int kind,
  int mode,
  int fbits)
{
__ESBMC_HIDE:;
  int is_unsigned = type & 0x10, q = type & 0x20;
  switch (type & 0xf)
  {
  case 2: /* Int32 */
  case 9: /* Float32 */
    __ESBMC_NEON_CONVERT(float, int32_t, uint32_t)
    break;
  case 3:  /* Int64 */
  case 10: /* Float64 */
    __ESBMC_NEON_CONVERT(double, int64_t, uint64_t)
    break;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
  }
}

#define __ESBMC_NEON_CONVERT_FN(name, V, kind, mode)                           \
  V __ESBMC_neon_##name(V a, int type)                                         \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_convert(&r, &a, type, kind, mode, 0);                         \
    return r;                                                                  \
  }

#define __ESBMC_NEON_FIXED_FN(name, V, kind)                                   \
  V __ESBMC_neon_##name(V a, int fbits, int type)                              \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    V r;                                                                       \
    __ESBMC_neon_convert(&r, &a, type, kind, __ESBMC_NEON_RND_Z, fbits);       \
    return r;                                                                  \
  }

#define __ESBMC_NEON_TO_INT_FNS(m, mode)                                       \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##_s32_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT, mode)                \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##q_s32_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT, mode)               \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##_u32_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT, mode)                \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##q_u32_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT, mode)               \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##_s64_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT, mode)                \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##q_s64_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT, mode)               \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##_u64_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT, mode)                \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vcvt##m##q_u64_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT, mode)

#define __ESBMC_NEON_TO_INTEGRAL_FNS(m, mode)                                  \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vrnd##m##_v, __esbmc_neon_d, __ESBMC_NEON_TO_INTEGRAL, mode)               \
  __ESBMC_NEON_CONVERT_FN(                                                     \
    vrnd##m##q_v, __esbmc_neon_q, __ESBMC_NEON_TO_INTEGRAL, mode)

__ESBMC_NEON_TO_INT_FNS(, __ESBMC_NEON_RND_Z)
__ESBMC_NEON_TO_INT_FNS(a, __ESBMC_NEON_RND_A)
__ESBMC_NEON_TO_INT_FNS(m, __ESBMC_NEON_RND_M)
__ESBMC_NEON_TO_INT_FNS(n, __ESBMC_NEON_RND_N)
__ESBMC_NEON_TO_INT_FNS(p, __ESBMC_NEON_RND_P)
__ESBMC_NEON_TO_INTEGRAL_FNS(, __ESBMC_NEON_RND_Z)
__ESBMC_NEON_TO_INTEGRAL_FNS(a, __ESBMC_NEON_RND_A)
__ESBMC_NEON_TO_INTEGRAL_FNS(m, __ESBMC_NEON_RND_M)
__ESBMC_NEON_TO_INTEGRAL_FNS(n, __ESBMC_NEON_RND_N)
__ESBMC_NEON_TO_INTEGRAL_FNS(p, __ESBMC_NEON_RND_P)
__ESBMC_NEON_TO_INTEGRAL_FNS(i, __ESBMC_NEON_RND_I)
__ESBMC_NEON_TO_INTEGRAL_FNS(x, __ESBMC_NEON_RND_I)
__ESBMC_NEON_CONVERT_FN(vcvt_f32_v, __esbmc_neon_d, __ESBMC_NEON_TO_FLOAT, 0)
__ESBMC_NEON_CONVERT_FN(vcvtq_f32_v, __esbmc_neon_q, __ESBMC_NEON_TO_FLOAT, 0)
__ESBMC_NEON_CONVERT_FN(vcvt_f64_v, __esbmc_neon_d, __ESBMC_NEON_TO_FLOAT, 0)
__ESBMC_NEON_CONVERT_FN(vcvtq_f64_v, __esbmc_neon_q, __ESBMC_NEON_TO_FLOAT, 0)
__ESBMC_NEON_FIXED_FN(vcvt_n_s32_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvtq_n_s32_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvt_n_u32_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvtq_n_u32_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvt_n_s64_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvtq_n_s64_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvt_n_u64_v, __esbmc_neon_d, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvtq_n_u64_v, __esbmc_neon_q, __ESBMC_NEON_TO_INT)
__ESBMC_NEON_FIXED_FN(vcvt_n_f32_v, __esbmc_neon_d, __ESBMC_NEON_TO_FLOAT)
__ESBMC_NEON_FIXED_FN(vcvtq_n_f32_v, __esbmc_neon_q, __ESBMC_NEON_TO_FLOAT)
__ESBMC_NEON_FIXED_FN(vcvt_n_f64_v, __esbmc_neon_d, __ESBMC_NEON_TO_FLOAT)
__ESBMC_NEON_FIXED_FN(vcvtq_n_f64_v, __esbmc_neon_q, __ESBMC_NEON_TO_FLOAT)

/* The float width conversions round each lane once in the current rounding
 * mode; widening is exact. Two f64 or four f32 lanes fill a Q vector. */
#define __ESBMC_NEON_RESIZE_LANE(j)                                            \
  if ((j) < n)                                                                 \
    z[j] = x[j];

#define __ESBMC_NEON_RESIZE_FN(name, VR, VA, TR, TA, lanes)                    \
  VR __ESBMC_neon_##name(VA a, int type)                                       \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    typedef TA XA __attribute__((vector_size(lanes * sizeof(TA))));            \
    typedef TR XR __attribute__((vector_size(lanes * sizeof(TR))));            \
    XA x = __builtin_bit_cast(XA, a);                                          \
    XR z;                                                                      \
    const int n = lanes;                                                       \
    __ESBMC_NEON_REP4(__ESBMC_NEON_RESIZE_LANE, 0)                             \
    return __builtin_bit_cast(VR, z);                                          \
  }

__ESBMC_NEON_RESIZE_FN(
  vcvt_f32_f64,
  __esbmc_neon_d,
  __esbmc_neon_q,
  float,
  double,
  2)
__ESBMC_NEON_RESIZE_FN(
  vcvt_f64_f32,
  __esbmc_neon_q,
  __esbmc_neon_d,
  double,
  float,
  2)
#ifdef __FLT16_MAX__
__ESBMC_NEON_RESIZE_FN(
  vcvt_f16_f32,
  __esbmc_neon_d,
  __esbmc_neon_q,
  _Float16,
  float,
  4)
__ESBMC_NEON_RESIZE_FN(
  vcvt_f32_f16,
  __esbmc_neon_q,
  __esbmc_neon_d,
  float,
  _Float16,
  4)
#endif

/* Byte j of the result is byte k = idx[j] of the tables laid end to end when
 * k is below their size, and otherwise 0 (vtbl, vqtbl) or byte j of fallback
 * (vqtbx). The NeonTypeFlags code only names the byte type. */
#define __ESBMC_NEON_TABLE_LANE(j)                                             \
  if ((j) < lanes)                                                             \
  {                                                                            \
    uint8_t k = ((const uint8_t *)idx)[j];                                     \
    ((uint8_t *)r)[j] = k < size   ? ((const uint8_t *)table)[k]               \
                        : fallback ? ((const uint8_t *)fallback)[j]            \
                                   : 0;                                        \
  }

void __ESBMC_neon_table(
  void *r,
  const void *fallback,
  const void *table,
  int size,
  const void *idx,
  int lanes)
{
__ESBMC_HIDE:;
  __ESBMC_NEON_REP16(__ESBMC_NEON_TABLE_LANE, 0)
}

#define __ESBMC_NEON_TABLES1(T) T t0
#define __ESBMC_NEON_TABLES2(T) T t0, T t1
#define __ESBMC_NEON_TABLES3(T) T t0, T t1, T t2
#define __ESBMC_NEON_TABLES4(T) T t0, T t1, T t2, T t3
#define __ESBMC_NEON_TABLE_ARGS1 t0
#define __ESBMC_NEON_TABLE_ARGS2 t0, t1
#define __ESBMC_NEON_TABLE_ARGS3 t0, t1, t2
#define __ESBMC_NEON_TABLE_ARGS4 t0, t1, t2, t3

/* N tables of type TT, indices and result of type R. */
#define __ESBMC_NEON_TBL_FN(name, N, TT, R)                                    \
  R __ESBMC_neon_##name(__ESBMC_NEON_TABLES##N(TT), R idx, int type)           \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    TT t[N] = {__ESBMC_NEON_TABLE_ARGS##N};                                    \
    R r;                                                                       \
    __ESBMC_neon_table(&r, 0, t, sizeof(t), &idx, sizeof(R));                  \
    return r;                                                                  \
  }

#define __ESBMC_NEON_TBX_FN(name, N, TT, R)                                    \
  R __ESBMC_neon_##name(R a, __ESBMC_NEON_TABLES##N(TT), R idx, int type)      \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    TT t[N] = {__ESBMC_NEON_TABLE_ARGS##N};                                    \
    R r;                                                                       \
    __ESBMC_neon_table(&r, &a, t, sizeof(t), &idx, sizeof(R));                 \
    return r;                                                                  \
  }

#define __ESBMC_NEON_TABLE_FNS(N)                                              \
  __ESBMC_NEON_TBL_FN(vtbl##N##_v, N, __esbmc_neon_d, __esbmc_neon_d)          \
  __ESBMC_NEON_TBL_FN(vqtbl##N##_v, N, __esbmc_neon_q, __esbmc_neon_d)         \
  __ESBMC_NEON_TBL_FN(vqtbl##N##q_v, N, __esbmc_neon_q, __esbmc_neon_q)        \
  __ESBMC_NEON_TBX_FN(vqtbx##N##_v, N, __esbmc_neon_q, __esbmc_neon_d)         \
  __ESBMC_NEON_TBX_FN(vqtbx##N##q_v, N, __esbmc_neon_q, __esbmc_neon_q)

__ESBMC_NEON_TABLE_FNS(1)
__ESBMC_NEON_TABLE_FNS(2)
__ESBMC_NEON_TABLE_FNS(3)
__ESBMC_NEON_TABLE_FNS(4)

/* vextq_u8(a, b, n) and the rest take the lanes from n on of a followed by
 * b. Lanes are moved whole, so only their size matters. */
#define __ESBMC_NEON_EXT_BYTE(j)                                               \
  if ((j) < w)                                                                 \
    r[j] = (j) + off < w ? a[(j) + off] : b[(j) + off - w];

#define __ESBMC_NEON_EXT(name, V, W)                                           \
  V __ESBMC_neon_##name(V a, V b, int n, int type)                             \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    int size;                                                                  \
    switch (type & 0xf)                                                        \
    {                                                                          \
    case 0:  /* Int8 */                                                        \
    case 4:  /* Poly8 */                                                       \
    case 12: /* MFloat8 */                                                     \
      size = 1;                                                                \
      break;                                                                   \
    case 1:  /* Int16 */                                                       \
    case 5:  /* Poly16 */                                                      \
    case 8:  /* Float16 */                                                     \
    case 11: /* BFloat16 */                                                    \
      size = 2;                                                                \
      break;                                                                   \
    case 2: /* Int32 */                                                        \
    case 9: /* Float32 */                                                      \
      size = 4;                                                                \
      break;                                                                   \
    case 3:  /* Int64 */                                                       \
    case 6:  /* Poly64 */                                                      \
    case 10: /* Float64 */                                                     \
      size = 8;                                                                \
      break;                                                                   \
    default:                                                                   \
      __ESBMC_assert(0, "unsupported NEON element type");                      \
      size = 1;                                                                \
    }                                                                          \
    int off = n * size, w = W;                                                 \
    V r;                                                                       \
    __ESBMC_NEON_REP16(__ESBMC_NEON_EXT_BYTE, 0)                               \
    return r;                                                                  \
  }

__ESBMC_NEON_EXT(vext_v, __esbmc_neon_d, 8)
__ESBMC_NEON_EXT(vextq_v, __esbmc_neon_q, 16)

/* Bytes in one lane of the type a NeonTypeFlags code names. */
static int __ESBMC_neon_esize(int type)
{
__ESBMC_HIDE:;
  switch (type & 0xf)
  {
  case 0:  /* Int8 */
  case 4:  /* Poly8 */
  case 12: /* MFloat8 */
    return 1;
  case 1: /* Int16 */
  case 5: /* Poly16 */
  case 8: /* Float16 */
    return 2;
  case 2: /* Int32 */
  case 9: /* Float32 */
    return 4;
  case 3:  /* Int64 */
  case 6:  /* Poly64 */
  case 10: /* Float64 */
    return 8;
  default:
    __ESBMC_assert(0, "unsupported NEON element type");
    return 1;
  }
}

/* vld1_dup reads one lane at p into every lane of the result. */
#define __ESBMC_NEON_DUP_BYTE(k)                                               \
  if ((k) < w)                                                                 \
    d[k] = s[(k) % es];

void __ESBMC_neon_dup(void *r, const void *p, int type)
{
__ESBMC_HIDE:;
  const int es = __ESBMC_neon_esize(type), w = type & 0x20 ? 16 : 8;
  signed char *d = r;
  const signed char *s = p;
  __ESBMC_NEON_REP16(__ESBMC_NEON_DUP_BYTE, 0)
}

__esbmc_neon_d __ESBMC_neon_vld1_dup_v(const void *p, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_d r;
  __ESBMC_neon_dup(&r, p, type);
  return r;
}

__esbmc_neon_q __ESBMC_neon_vld1q_dup_v(const void *p, int type)
{
__ESBMC_HIDE:;
  __esbmc_neon_q r;
  __ESBMC_neon_dup(&r, p, type);
  return r;
}

/* vzip, vuzp and vtrn write two vectors at ret. Lane o of that pair is lane
 * src of a followed by b:
 * - vzip interleaves a and b;
 * - vuzp takes the even lanes, then the odd ones;
 * - vtrn transposes each 2x2 block: lanes 2i and 2i + 1 of the first vector
 *   are a[2i] and b[2i], those of the second a[2i + 1] and b[2i + 1]. */
enum
{
  __ESBMC_NEON_ZIP,
  __ESBMC_NEON_UZP,
  __ESBMC_NEON_TRN
};

#define __ESBMC_NEON_PERMUTE_BYTE(k)                                           \
  if ((k) < 2 * w)                                                             \
  {                                                                            \
    int o = (k) / es, l = o % lanes, src;                                      \
    if (op == __ESBMC_NEON_ZIP)                                                \
      src = o % 2 ? lanes + o / 2 : o / 2;                                     \
    else if (op == __ESBMC_NEON_UZP)                                           \
      src = o < lanes ? 2 * o : 2 * (o - lanes) + 1;                           \
    else                                                                       \
      src = l % 2 ? lanes + l - 1 + o / lanes : l + o / lanes;                 \
    d[k] =                                                                     \
      src < lanes ? x[src * es + (k) % es] : y[(src - lanes) * es + (k) % es]; \
  }

void __ESBMC_neon_permute(
  void *ret,
  const void *a,
  const void *b,
  int type,
  int op)
{
__ESBMC_HIDE:;
  const int es = __ESBMC_neon_esize(type), w = type & 0x20 ? 16 : 8;
  const int lanes = w / es;
  signed char *d = ret;
  const signed char *x = a, *y = b;
  __ESBMC_NEON_REP16(__ESBMC_NEON_PERMUTE_BYTE, 0)
  __ESBMC_NEON_REP16(__ESBMC_NEON_PERMUTE_BYTE, 16)
}

#define __ESBMC_NEON_PERMUTE_FN(name, V, op)                                   \
  void __ESBMC_neon_##name(void *ret, V a, V b, int type)                      \
  {                                                                            \
  __ESBMC_HIDE:;                                                               \
    __ESBMC_neon_permute(ret, &a, &b, type, op);                               \
  }

__ESBMC_NEON_PERMUTE_FN(vzip_v, __esbmc_neon_d, __ESBMC_NEON_ZIP)
__ESBMC_NEON_PERMUTE_FN(vzipq_v, __esbmc_neon_q, __ESBMC_NEON_ZIP)
__ESBMC_NEON_PERMUTE_FN(vuzp_v, __esbmc_neon_d, __ESBMC_NEON_UZP)
__ESBMC_NEON_PERMUTE_FN(vuzpq_v, __esbmc_neon_q, __ESBMC_NEON_UZP)
__ESBMC_NEON_PERMUTE_FN(vtrn_v, __esbmc_neon_d, __ESBMC_NEON_TRN)
__ESBMC_NEON_PERMUTE_FN(vtrnq_v, __esbmc_neon_q, __ESBMC_NEON_TRN)
