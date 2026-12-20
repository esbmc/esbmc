// #11170: vqtbx1q keeps the destination byte for an index past the table, so
// the lane is 200, not the 0 that vqtbl1q would give.
#include <assert.h>
#include <stdint.h>
typedef signed char Q __attribute__((vector_size(16)));
Q __ESBMC_neon_vqtbx1q_v(Q, Q, Q, int);
typedef uint8_t u8x16 __attribute__((vector_size(16)));
#define BC(T, v) __builtin_bit_cast(T, v)

int main(void)
{
  u8x16 t = {1}, idx = {16}, a = {200};
  u8x16 r = BC(u8x16, __ESBMC_neon_vqtbx1q_v(BC(Q, a), BC(Q, t), BC(Q, idx), 48));
  assert(r[0] == 0);
  return 0;
}
