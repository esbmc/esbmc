// #11170: the NEON models of vld1_dup, vzip, vuzp and vtrn, called directly
// so the test also runs on hosts whose clang has no <arm_neon.h>.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
D __ESBMC_neon_vld1_dup_v(const void *, int);
Q __ESBMC_neon_vld1q_dup_v(const void *, int);
void __ESBMC_neon_vzip_v(void *, D, D, int);
void __ESBMC_neon_vuzp_v(void *, D, D, int);
void __ESBMC_neon_vtrn_v(void *, D, D, int);
void __ESBMC_neon_vzipq_v(void *, Q, Q, int);
void __ESBMC_neon_vuzpq_v(void *, Q, Q, int);
void __ESBMC_neon_vtrnq_v(void *, Q, Q, int);
typedef int16_t s16x4 __attribute__((vector_size(8)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
typedef int32_t s32x4 __attribute__((vector_size(16)));
typedef double f64x2 __attribute__((vector_size(16)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  int16_t h = 0x1234;
  s16x4 hd = BC(s16x4, __ESBMC_neon_vld1_dup_v(&h, 1));
  assert(hd[0] == 0x1234 && hd[1] == 0x1234 && hd[3] == 0x1234);
  double g = 2.5;
  f64x2 gd = BC(f64x2, __ESBMC_neon_vld1q_dup_v(&g, 42));
  assert(gd[0] == 2.5 && gd[1] == 2.5);

  s16x4 a = {0, 1, 2, 3}, b = {10, 11, 12, 13}, r[2];
  __ESBMC_neon_vzip_v(r, BC(D, a), BC(D, b), 1);
  assert(r[0][0] == 0 && r[0][1] == 10 && r[0][2] == 1 && r[0][3] == 11);
  assert(r[1][0] == 2 && r[1][1] == 12 && r[1][2] == 3 && r[1][3] == 13);
  __ESBMC_neon_vuzp_v(r, BC(D, a), BC(D, b), 1);
  assert(r[0][0] == 0 && r[0][1] == 2 && r[0][2] == 10 && r[0][3] == 12);
  assert(r[1][0] == 1 && r[1][1] == 3 && r[1][2] == 11 && r[1][3] == 13);
  __ESBMC_neon_vtrn_v(r, BC(D, a), BC(D, b), 1);
  assert(r[0][0] == 0 && r[0][1] == 10 && r[0][2] == 2 && r[0][3] == 12);
  assert(r[1][0] == 1 && r[1][1] == 11 && r[1][2] == 3 && r[1][3] == 13);

  u8x8 ua = {0, 1, 2, 3, 4, 5, 6, 7}, ub = {8, 9, 10, 11, 12, 13, 14, 15};
  u8x8 ur[2];
  __ESBMC_neon_vzip_v(ur, BC(D, ua), BC(D, ub), 16);
  assert(ur[0][0] == 0 && ur[0][1] == 8 && ur[0][7] == 11);
  assert(ur[1][0] == 4 && ur[1][7] == 15);

  s32x4 wa = {0, 1, 2, 3}, wb = {4, 5, 6, 7}, wr[2];
  __ESBMC_neon_vzipq_v(wr, BC(Q, wa), BC(Q, wb), 34);
  assert(wr[0][1] == 4 && wr[0][2] == 1 && wr[1][0] == 2 && wr[1][3] == 7);
  __ESBMC_neon_vuzpq_v(wr, BC(Q, wa), BC(Q, wb), 34);
  assert(wr[0][2] == 4 && wr[0][3] == 6 && wr[1][0] == 1 && wr[1][3] == 7);
  __ESBMC_neon_vtrnq_v(wr, BC(Q, wa), BC(Q, wb), 34);
  assert(wr[0][1] == 4 && wr[0][2] == 2 && wr[1][1] == 5 && wr[1][2] == 3);
  return 0;
}
