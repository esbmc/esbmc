#include <stdint.h>
int g[16];
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  int d = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  int code = i < 9 ? 5 : c ? 2 : -1;
  if (code == 5)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  int deep = c == 1 ? 1 : c == 2 ? 2 : j < 9 ? 3 : c == 4 ? 4 : 0;
  if (3 == deep)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  int either = c ? (k < 9 ? 5 : 2) : (d ? d > 0 : -1);
  if (either == 5)
    *(int *)(base + 4 * k) = 3;
  __ESBMC_assert(g[0] <= 3, "last store");
  return 0;
}
