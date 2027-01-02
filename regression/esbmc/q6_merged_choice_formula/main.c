#include <stdint.h>
int g[16];
int status(unsigned i)
{
  if (i >= 9)
    return -1;
  return 5;
}
int main(void)
{
  uintptr_t base = (uintptr_t)g;
  int c = __VERIFIER_nondet_int();
  unsigned i = __VERIFIER_nondet_uint();
  int code;
  if (i < 9)
    code = 5;
  else
    code = -1;
  if (code == 5)
    *(int *)(base + 4 * i) = 1;
  unsigned j = __VERIFIER_nondet_uint();
  int chain = 0;
  if (c == 1)
    chain = 1;
  else if (j < 9)
    chain = 3;
  else if (c == 2)
    chain = 2;
  if (chain == 3)
    *(int *)(base + 4 * j) = 2;
  unsigned k = __VERIFIER_nondet_uint();
  int ok = 0;
  if (k < 9)
    ok = 1;
  if (ok)
    *(int *)(base + 4 * k) = 3;
  unsigned l = __VERIFIER_nondet_uint();
  _Bool valid = 1;
  if (l >= 9)
    valid = 0;
  if (valid)
    *(int *)(base + 4 * l) = 4;
  unsigned n = __VERIFIER_nondet_uint();
  _Bool found = 0;
  if (n < 9)
    found = 1;
  if (found)
    *(int *)(base + 4 * n) = 5;
  unsigned m = __VERIFIER_nondet_uint();
  if (status(m) == 5)
    *(int *)(base + 4 * m) = 5;
  __ESBMC_assert(g[0] <= 5, "last store");
  return 0;
}
