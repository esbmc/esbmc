// #11154: LD1 has no alignment requirement, so loading 16 in-bounds bytes
// from a packed struct member is valid. Calls the NEON model directly so the
// test also runs on hosts whose clang has no <arm_neon.h>.
#include <stdint.h>

void __ESBMC_neon_move(void *, void *, int, int, int, int, int);

struct __attribute__((packed)) S
{
  uint8_t tag;
  uint8_t data[16];
};

int main(void)
{
  struct S s = {0};
  uint32_t r[4] __attribute__((aligned(16)));
  /* uint32 lanes, 128-bit vector, one vector, contiguous, load, typed */
  __ESBMC_neon_move(s.data, r, 0x32, 1, 0, 1, 0);
  __ESBMC_assert(r[0] == 1, "zero-initialised bytes do not load as one");
  return 0;
}
