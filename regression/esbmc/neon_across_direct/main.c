// #11170: the NEON reductions across the lanes, called directly so the test
// also runs on hosts whose clang has no <arm_neon.h>. An integer sum wraps
// (vaddlv widens instead), a float sum is pairwise as FADDP is, and float
// max/min follow FMAXV/FMINV.
#include <assert.h>
#include <math.h>
#include <stdint.h>
typedef int8_t s8x8 __attribute__((vector_size(8)));
typedef uint8_t u8x16 __attribute__((vector_size(16)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));
typedef int16_t s16x8 __attribute__((vector_size(16)));
typedef int32_t s32x2 __attribute__((vector_size(8)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef int64_t s64x2 __attribute__((vector_size(16)));
typedef float f32x2 __attribute__((vector_size(8)));
typedef float f32x4 __attribute__((vector_size(16)));
typedef double f64x2 __attribute__((vector_size(16)));
int8_t __ESBMC_neon_vaddv_s8(s8x8);
uint8_t __ESBMC_neon_vaddvq_u8(u8x16);
uint16_t __ESBMC_neon_vaddv_u16(u16x4);
int64_t __ESBMC_neon_vaddvq_s64(s64x2);
uint16_t __ESBMC_neon_vaddlvq_u8(u8x16);
int32_t __ESBMC_neon_vaddlvq_s16(s16x8);
int64_t __ESBMC_neon_vaddlv_s32(s32x2);
float __ESBMC_neon_vaddvq_f32(f32x4);
double __ESBMC_neon_vaddvq_f64(f64x2);
int8_t __ESBMC_neon_vmaxv_s8(s8x8);
int8_t __ESBMC_neon_vminv_s8(s8x8);
uint8_t __ESBMC_neon_vmaxvq_u8(u8x16);
uint8_t __ESBMC_neon_vminvq_u8(u8x16);
int16_t __ESBMC_neon_vmaxvq_s16(s16x8);
int32_t __ESBMC_neon_vminv_s32(s32x2);
uint32_t __ESBMC_neon_vmaxvq_u32(u32x4);
float __ESBMC_neon_vmaxvq_f32(f32x4);
float __ESBMC_neon_vminvq_f32(f32x4);
float __ESBMC_neon_vmaxv_f32(f32x2);
float __ESBMC_neon_vminv_f32(f32x2);
double __ESBMC_neon_vmaxvq_f64(f64x2);
int main(void)
{
  s8x8 a = {100, 100, 100, -128, 1, 2, 3, 4};
  assert(__ESBMC_neon_vaddv_s8(a) == -74);
  assert(__ESBMC_neon_vmaxv_s8(a) == 100 && __ESBMC_neon_vminv_s8(a) == -128);
  u8x16 b = {200, 200, 200, 200, 200, 200, 200, 200,
             200, 200, 200, 200, 200, 200, 200, 200};
  assert(__ESBMC_neon_vaddvq_u8(b) == 128);
  assert(__ESBMC_neon_vaddlvq_u8(b) == 3200);
  b[9] = 255;
  b[15] = 3;
  assert(__ESBMC_neon_vmaxvq_u8(b) == 255 && __ESBMC_neon_vminvq_u8(b) == 3);
  u16x4 c = {65535, 65535, 2, 3};
  assert(__ESBMC_neon_vaddv_u16(c) == 3);
  s16x8 d = {-5, -32768, 7, 32767, 0, 1, 2, 3};
  assert(__ESBMC_neon_vmaxvq_s16(d) == 32767);
  assert(__ESBMC_neon_vaddlvq_s16(d) == 7);
  s32x2 e = {-2147483647 - 1, 5};
  assert(__ESBMC_neon_vminv_s32(e) == -2147483647 - 1);
  assert(__ESBMC_neon_vaddlv_s32(e) == -2147483643ll);
  u32x4 g = {1, 4294967295u, 3, 0};
  assert(__ESBMC_neon_vmaxvq_u32(g) == 4294967295u);
  s64x2 h = {9223372036854775807ll, 5};
  assert(__ESBMC_neon_vaddvq_s64(h) == -9223372036854775807ll + 3);

  f32x4 p = {1e8f, 1.0f, -1e8f, 1.0f};
  assert(__ESBMC_neon_vaddvq_f32(p) == 0.0f);
  f64x2 q = {0.5, 0.25};
  assert(__ESBMC_neon_vaddvq_f64(q) == 0.75);
  assert(__ESBMC_neon_vmaxvq_f32(p) == 1e8f && __ESBMC_neon_vminvq_f32(p) == -1e8f);
  f32x4 n = {1.0f, NAN, -3.0f, 2.0f};
  assert(isnan(__ESBMC_neon_vmaxvq_f32(n)) && isnan(__ESBMC_neon_vminvq_f32(n)));
  f32x2 z = {-0.0f, 0.0f};
  assert(!signbit(__ESBMC_neon_vmaxv_f32(z)) && signbit(__ESBMC_neon_vminv_f32(z)));
  f64x2 r = {-1.5, -2.5};
  assert(__ESBMC_neon_vmaxvq_f64(r) == -1.5);
  return 0;
}
