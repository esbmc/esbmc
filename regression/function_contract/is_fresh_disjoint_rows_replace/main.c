/* is_fresh_disjoint_rows_replace:
 * Two rows of one array are separate byte ranges, so passing them to two
 * __ESBMC_is_fresh parameters meets the separation the callee assumes. */
#include <stdint.h>

void absorb(uint8_t *a, const uint8_t *b)
{
  __ESBMC_requires(__ESBMC_is_fresh(a, 8));
  __ESBMC_requires(__ESBMC_is_fresh(b, 8));
  __ESBMC_assigns(a[0]);
  __ESBMC_ensures(a[0] == b[0]);
  a[0] = b[0];
}

int main(void)
{
  uint8_t seed[2][8];
  seed[1][0] = 7;
  absorb(seed[0], seed[1]);
  __ESBMC_assert(seed[0][0] == 7, "implied by the ensures");
  __ESBMC_assert(seed[1][0] == 7, "outside the assigns");
  return 0;
}
