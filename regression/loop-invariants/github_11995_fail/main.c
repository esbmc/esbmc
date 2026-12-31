#include <stddef.h>
#define MAX 64

int *fill(int *d, int c, size_t n)
{
  size_t q, p;
  __ESBMC_requires(n <= MAX && __ESBMC_is_fresh(d, MAX * sizeof(int)));
  __ESBMC_ensures(__ESBMC_forall(&q, !(q < n) || d[q] == c));
  int *ret = d;
  const size_t n0 = n;
  __ESBMC_loop_invariant(n <= n0 && d == ret + (n0 - n));
  __ESBMC_loop_invariant(__ESBMC_forall(&p, !(p < n0 - n) || ret[p] == c));
  while (n) { *d = c + 1; d++; n--; }
  return ret;
}
int main(void){return 0;}
