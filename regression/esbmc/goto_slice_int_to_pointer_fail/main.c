// Only a sliced step takes a's address, yet an int-to-pointer cast can name a
// (#9272).
#include <stdint.h>
uintptr_t nondet_uintptr(void);
int main(void)
{
  int a = 1, b = 2;
  int *q = &a;
  (void)q;
  int *p = (int *)nondet_uintptr();
  __ESBMC_assert(
    __ESBMC_POINTER_OBJECT(p) <= 1 || __ESBMC_same_object(p, &b),
    "p names null, an invalid object or b");
  return 0;
}
