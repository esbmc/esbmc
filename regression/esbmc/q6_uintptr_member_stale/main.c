#include <stdint.h>
int x = 1, y = 2, z = 3;
struct holder
{
  int *f;
};
int main(void)
{
  struct holder h;
  h.f = __VERIFIER_nondet_int() ? &x : &y;
  uintptr_t a = (uintptr_t)h.f;
  h.f = &z;
  int *q = (int *)a;
  __ESBMC_assert(*q == 1 || *q == 2, "the integer keeps the old member");
  return 0;
}
