#include <assert.h>

unsigned int __VERIFIER_nondet_uint(void);

int main(void)
{
  unsigned int x = __VERIFIER_nondet_uint();
  __ESBMC_assume(x >= 250u);
  __ESBMC_assume(x <= 263u);

  // One wrap gives [250, 255] and [0, 7], so 42 is unreachable.
  unsigned char y = (unsigned char)x;
  unsigned int z = 0;
  for (int i = 0; i < 2; ++i)
    z = y;
  assert(z != 42);
  return 0;
}
