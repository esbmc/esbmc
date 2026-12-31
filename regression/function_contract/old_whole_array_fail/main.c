/* old_whole_array_fail:
 * The whole-array snapshot still catches a write to an element the ensures
 * says is unchanged. */
#include <stdint.h>

uint8_t a[4];

void f(void)
{
  __ESBMC_assigns(a);
  __ESBMC_ensures(a[2] == __ESBMC_old(a)[2]);
  a[2] = a[2] + 1;
}
