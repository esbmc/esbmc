/* old_under_ternary_in_forall_fail:
 * The invariant still binds k when the loop breaks it: an element stored
 * as x[i] + 1 contradicts the x[k] arm. */
#include <stddef.h>
#include <stdint.h>

void f(uint8_t *r, const uint8_t *x, size_t len, uint8_t b)
{
  __ESBMC_requires(len <= 4294967295U);
  __ESBMC_requires(__ESBMC_is_fresh(r, len));
  __ESBMC_requires(__ESBMC_is_fresh(x, len));
  __ESBMC_ensures(1);
  size_t i;
  uint32_t k;
  __ESBMC_loop_invariant(i <= len);
  __ESBMC_loop_invariant(__ESBMC_forall(
    &k, !(k < (uint32_t)i) || r[k] == (b == 0 ? x[k] : __ESBMC_old(r)[k])));
  for (i = 0; i < len; i++)
    r[i] = b == 0 ? x[i] + 1 : r[i];
}
