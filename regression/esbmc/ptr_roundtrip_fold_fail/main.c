#include <stdint.h>
int a, b;
int main()
{
  int *q = __VERIFIER_nondet_int() ? &a : &b;
  int *p = (int *)(uintptr_t)q;
  __ESBMC_assert(p != q, "round trip changes the pointer");
  return 0;
}
