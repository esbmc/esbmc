/* #12149: a stack array passed to a void * parameter satisfies is_fresh. */
#include <stddef.h>
#include <stdint.h>
void g(void *a, size_t n)
{
  __ESBMC_requires(n <= 1024);
  __ESBMC_requires(__ESBMC_is_fresh(a, n));
}
void f(void)
{
  __ESBMC_ensures(1);
  uint8_t buf[504];
  g(buf, sizeof(buf) + 1);
}
