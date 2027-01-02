#include <stdint.h>
int x = 1, y = 2, z = 3;
int main(void)
{
  int *ptrs[2] = {&x, &y};
  unsigned n = (unsigned)__VERIFIER_nondet_int();
  unsigned i = n + 1u;
  uintptr_t a = (uintptr_t)ptrs[(i - 1u) & 1u];
  i = 0;
  ptrs[0] = &z;
  ptrs[1] = &z;
  int *q = (int *)a;
  __ESBMC_assert(
    *q != ((n & 1u) == 0 ? 1 : 2), "the integer keeps the old element");
  return 0;
}
