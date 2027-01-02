#include <stddef.h>
#define MAX 64

int nonzero(const unsigned char *l, size_t n)
{
  size_t q, p;
  __ESBMC_requires(n <= MAX && __ESBMC_is_fresh(l, MAX));
  __ESBMC_ensures((__ESBMC_return_value == 0) == __ESBMC_forall(&q, !(q < n) || l[q] == 0));
  const unsigned char *l0 = l;
  const size_t n0 = n;
  __ESBMC_loop_invariant(n <= n0 && l == l0 + (n0 - n));
  __ESBMC_loop_invariant(__ESBMC_forall(&p, !(p < n0 - n) || l0[p] == 1));
  for (; n && *l == 0; n--, l++);
  return n != 0;
}
int main(void) { return 0; }
