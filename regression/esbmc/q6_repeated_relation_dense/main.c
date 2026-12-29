#include <stdint.h>
#define ABOVE(w) (a <= w && b <= w && c <= w && d <= w)
int g[16];
int main(void)
{
  unsigned i = __VERIFIER_nondet_uint();
  unsigned a = i, b = i, c = i, d = i;
  for (int k = 0; k < 10; k++)
  {
    unsigned p = __VERIFIER_nondet_uint();
    unsigned q = __VERIFIER_nondet_uint();
    unsigned r = __VERIFIER_nondet_uint();
    unsigned s = __VERIFIER_nondet_uint();
    if (!(ABOVE(p) && ABOVE(q) && ABOVE(r) && ABOVE(s)))
      return 0;
    a = p, b = q, c = r, d = s;
  }
  int *p = (int *)((uintptr_t)g + 4 * i);
  __ESBMC_assert((uintptr_t)p == (uintptr_t)g + 4 * i, "p");
  return 0;
}
