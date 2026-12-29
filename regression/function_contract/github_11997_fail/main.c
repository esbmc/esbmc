#include <stddef.h>
/* #11997: __ESBMC_old(n[q - 1]) under ?: or a negated guard */
void f(unsigned char *n, size_t len)
{
  size_t q;
  __ESBMC_requires(len <= 4 && __ESBMC_is_fresh(n, 4));
  __ESBMC_ensures(__ESBMC_forall(&q, !(q < len) ||
    ((q == 0 ? 1 : __ESBMC_old(n[q - 1]) == 0xFF) || n[q] == __ESBMC_old(n[q]))));
  __ESBMC_ensures(__ESBMC_forall(&q, !(q < len) ||
    (!(q == 0 || __ESBMC_old(n[q - 1]) == 0xFF) || n[q] == __ESBMC_old(n[q]))));
  n[2] = n[2] + 1;
}
