/* old_whole_array:
 * __ESBMC_old(a) of an array snapshots the whole array, so __ESBMC_old(a)[1]
 * reads the pre-state of a[1]. The snapshot used to hold only a[0], and the
 * [1] then indexed a scalar, an ill-typed formula every solver rejects. */
#include <stdint.h>

uint8_t a[4];

void f(void)
{
  __ESBMC_assigns(a);
  __ESBMC_ensures(a[1] == (uint8_t)(__ESBMC_old(a)[1] + 1));
  __ESBMC_ensures(a[2] == __ESBMC_old(a)[2]);
  a[1] = a[1] + 1;
}
