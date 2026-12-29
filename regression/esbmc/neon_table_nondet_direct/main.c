// #11170: on a nondet index, vqtbl1q reads that byte of the table, or gives 0
// past its 16 bytes, and vqtbx1q keeps the destination byte there instead.
#include <assert.h>
#include <stdint.h>
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vqtbl1q_v(Q, Q, int);
Q __ESBMC_neon_vqtbx1q_v(Q, Q, Q, int);
typedef uint8_t u8x16 __attribute__((vector_size(16)));
uint8_t nondet_u8(void);
#define BC(T, v) __builtin_bit_cast(T, v)

int main(void)
{
  u8x16 t = {5, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3};
  uint8_t k = nondet_u8();
  u8x16 idx = {k};
  u8x16 r = BC(u8x16, __ESBMC_neon_vqtbl1q_v(BC(Q, t), BC(Q, idx), 48));
  assert(r[0] == (k < 16 ? t[k] : 0));
  assert(r[1] == 5);
  u8x16 a = {200};
  r = BC(u8x16, __ESBMC_neon_vqtbx1q_v(BC(Q, a), BC(Q, t), BC(Q, idx), 48));
  assert(r[0] == (k < 16 ? t[k] : 200));
  return 0;
}
