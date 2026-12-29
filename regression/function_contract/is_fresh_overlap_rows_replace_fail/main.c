/* is_fresh_overlap_rows_replace_fail:
 * Byte ranges that share bytes within one array are not separate, so the
 * __ESBMC_is_fresh separation still fails at the replace site. */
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
  absorb(seed[0], &seed[0][4]);
  return 0;
}
