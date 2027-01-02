// Issue #12148: aliasing at another offset still violates is_fresh
#include <stddef.h>
void g(const unsigned char *a, const unsigned char *b, size_t n)
{
  __ESBMC_requires(__ESBMC_is_fresh(a, n));
  __ESBMC_requires(a == b || __ESBMC_is_fresh(b, n));
}
int main()
{
  unsigned char p[2] = {1, 2};
  g(&p[0], &p[1], 1);
  return 0;
}
