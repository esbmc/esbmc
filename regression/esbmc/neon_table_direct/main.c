// #11170: the NEON table lookups (vtbl, vqtbl, vqtbx), called directly so
// the test also runs on hosts whose clang has no <arm_neon.h>. An index past
// the tables gives 0, or for vqtbx keeps the destination byte.
#include <assert.h>
#include <stdint.h>
typedef signed char D __attribute__((vector_size(8)));
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vqtbl1q_v(Q, Q, int);
Q __ESBMC_neon_vqtbl4q_v(Q, Q, Q, Q, Q, int);
D __ESBMC_neon_vqtbl2_v(Q, Q, D, int);
D __ESBMC_neon_vqtbx3_v(D, Q, Q, Q, D, int);
Q __ESBMC_neon_vqtbx1q_v(Q, Q, Q, int);
D __ESBMC_neon_vtbl1_v(D, D, int);
D __ESBMC_neon_vtbl3_v(D, D, D, D, int);
typedef uint8_t u8x16 __attribute__((vector_size(16)));
typedef uint8_t u8x8 __attribute__((vector_size(8)));
#define BC(T, v) __builtin_bit_cast(T, v)
int main(void)
{
  u8x16 t[4];
  for (int k = 0; k < 64; ++k)
    t[k / 16][k % 16] = (uint8_t)(3 * k);
  u8x16 iq = {0, 15, 16, 31, 47, 63, 64, 255, 1, 2, 3, 4, 5, 6, 7, 8};
  u8x16 r = BC(u8x16, __ESBMC_neon_vqtbl1q_v(BC(Q, t[0]), BC(Q, iq), 48));
  assert(r[0] == 0 && r[1] == 45 && r[2] == 0 && r[7] == 0 && r[8] == 3);
  r = BC(u8x16, __ESBMC_neon_vqtbl4q_v(BC(Q, t[0]), BC(Q, t[1]), BC(Q, t[2]),
                                       BC(Q, t[3]), BC(Q, iq), 48));
  assert(r[2] == 48 && r[3] == 93 && r[4] == 141 && r[5] == 189);
  assert(r[6] == 0 && r[7] == 0);
  u8x8 id = {0, 15, 16, 31, 32, 200, 9, 30};
  u8x8 d = BC(u8x8, __ESBMC_neon_vqtbl2_v(BC(Q, t[0]), BC(Q, t[1]), BC(D, id), 16));
  assert(d[1] == 45 && d[2] == 48 && d[3] == 93 && d[4] == 0 && d[5] == 0);
  u8x8 a = {7, 7, 7, 7, 7, 7, 7, 7};
  d = BC(u8x8, __ESBMC_neon_vqtbx3_v(BC(D, a), BC(Q, t[0]), BC(Q, t[1]),
                                     BC(Q, t[2]), BC(D, id), 16));
  assert(d[4] == 96 && d[5] == 7 && d[6] == 27);
  u8x16 aq = {9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9};
  r = BC(u8x16, __ESBMC_neon_vqtbx1q_v(BC(Q, aq), BC(Q, t[0]), BC(Q, iq), 48));
  assert(r[1] == 45 && r[2] == 9 && r[7] == 9 && r[8] == 3);

  u8x8 s0 = {10, 11, 12, 13, 14, 15, 16, 17};
  u8x8 s1 = {20, 21, 22, 23, 24, 25, 26, 27};
  u8x8 s2 = {30, 31, 32, 33, 34, 35, 36, 37};
  u8x8 ix = {0, 7, 8, 15, 16, 23, 24, 255};
  d = BC(u8x8, __ESBMC_neon_vtbl1_v(BC(D, s0), BC(D, ix), 16));
  assert(d[0] == 10 && d[1] == 17 && d[2] == 0 && d[7] == 0);
  d = BC(u8x8, __ESBMC_neon_vtbl3_v(BC(D, s0), BC(D, s1), BC(D, s2), BC(D, ix), 16));
  assert(d[2] == 20 && d[3] == 27 && d[4] == 30 && d[5] == 37 && d[6] == 0);
  return 0;
}
