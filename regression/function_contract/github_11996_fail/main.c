// #11996: __ESBMC_return_value keeps type int inside a quantifier
#include <stddef.h>
void *at(const void *m, size_t k)
{
  size_t q;
  __ESBMC_requires(k < 3 && __ESBMC_is_fresh(m, 4));
  __ESBMC_ensures(__ESBMC_forall(&q, !(q < 4) ||
    (const unsigned char *)__ESBMC_return_value == (const unsigned char *)m + k));
  return (void *)((const unsigned char *)m + k + 1);
}
