// Issue #12148: a conditionally fresh parameter may alias the fresh one
#include <stddef.h>
void g(const unsigned char *a, const unsigned char *b, size_t n)
{
  __ESBMC_requires(__ESBMC_is_fresh(a, n));
  __ESBMC_requires(a == b || __ESBMC_is_fresh(b, n));
}
int main()
{
  unsigned char p = 1;
  g(&p, &p, 1);
  return 0;
}
