/* old_whole_array_via_ptr:
 * The same snapshot of an array reached through a cast pointer, the form
 * mlkem-native uses for its `c` buffer in `crypto_kem_enc`. */
#include <stdint.h>

void f(uint8_t *c)
{
  __ESBMC_requires(__ESBMC_is_fresh(c, 4));
  __ESBMC_assigns(*(uint8_t(*)[4])c);
  __ESBMC_ensures(c[1] == (uint8_t)(__ESBMC_old(*(uint8_t(*)[4])c)[1] + 1));
  __ESBMC_ensures(c[2] == __ESBMC_old(*(uint8_t(*)[4])c)[2]);
  c[1] = c[1] + 1;
}
