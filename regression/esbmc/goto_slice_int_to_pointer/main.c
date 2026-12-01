#include <stdint.h>
uintptr_t nondet_uintptr(void);
int main(void)
{
  int a = 1, b = 2;
  int *p = (int *)nondet_uintptr();
  __ESBMC_assert(
    __ESBMC_POINTER_OBJECT(p) <= 1 || __ESBMC_same_object(p, &b),
    "p names null, an invalid object or b");
  return 0;
}
