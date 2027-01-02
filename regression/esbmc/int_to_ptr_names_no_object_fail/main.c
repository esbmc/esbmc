// The integer may be the address of a, and the cast then names a.
#include <stdint.h>

uintptr_t nondet_uptr(void);

int main(void)
{
  char a;
  char *pa = &a;
  char *q = (char *)nondet_uptr();
  __ESBMC_assert(q != pa, "never names a");
  return 0;
}
